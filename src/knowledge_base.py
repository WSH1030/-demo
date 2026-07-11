"""
知识库模块 - ChromaDB 本地向量库 + 混合分片策略
=====================================
核心功能：
1. 文档入库 pipeline：格式检测 -> 解析 -> 混合分片 -> 向量化 -> ChromaDB
2. 语义检索：按品类隔离，top-k=5
3. Query 扩写：短 query 用 LLM 补全语义
"""

import os
import logging
import json
from pathlib import Path
from typing import List, Dict, Optional
from datetime import datetime

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

from src.config import (
    CHUNK_SIZE, CHUNK_OVERLAP, CHUNK_SIZE_LONG, CHUNK_OVERLAP_LONG,
    MAX_HEADER_CHUNK_SIZE, CATEGORIES, EMBEDDING_MODEL, CATEGORY_MAP,
    DEFAULT_TOP_K, QUERY_EXPAND_MIN_LEN, TEMPERATURE_EXPAND,
    DATA_DIR, CHROMA_DIR, MOCK_MODE,
)
from src.llm_service import call_llm

logger = logging.getLogger(__name__)

SUPPORTED_FORMATS = {".txt", ".pdf", ".docx", ".xlsx", ".csv"}

# ============================================================
# 第一关：格式检测
# ============================================================

def detect_format(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext in SUPPORTED_FORMATS:
        return ext
    return ""


# ============================================================
# 第二关：文档解析
# ============================================================

def parse_document(file_path: str, ext: str) -> List[Document]:
    if ext == ".txt":
        return _parse_txt(file_path)
    elif ext == ".pdf":
        return _parse_pdf(file_path)
    elif ext == ".docx":
        return _parse_docx(file_path)
    elif ext == ".xlsx":
        return _parse_xlsx(file_path)
    elif ext == ".csv":
        return _parse_csv(file_path)
    else:
        raise ValueError(f"不支持格式: {ext}")


def _parse_txt(file_path: str) -> List[Document]:
    with open(file_path, "r", encoding="utf-8") as f:
        text = f.read()
    return [Document(page_content=text, metadata={"source": file_path})]


def _parse_pdf(file_path: str) -> List[Document]:
    try:
        from PyPDF2 import PdfReader
        reader = PdfReader(file_path)
        docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text.strip():
                docs.append(Document(page_content=text, metadata={"source": file_path, "page": i + 1}))
        return docs
    except ImportError:
        logger.warning("PyPDF2 未安装，尝试 PyMuPDF")
        try:
            import fitz
            doc = fitz.open(file_path)
            docs = []
            for i, page in enumerate(doc):
                text = page.get_text()
                if text.strip():
                    docs.append(Document(page_content=text, metadata={"source": file_path, "page": i + 1}))
            doc.close()
            return docs
        except ImportError:
            logger.error("PDF 解析库未安装")
            return []


def _parse_docx(file_path: str) -> List[Document]:
    try:
        from docx import Document as DocxDocument
        doc = DocxDocument(file_path)
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        text = "\n\n".join(paragraphs)
        return [Document(page_content=text, metadata={"source": file_path})]
    except ImportError:
        logger.error("python-docx 未安装")
        return []


def _parse_xlsx(file_path: str) -> List[Document]:
    try:
        from openpyxl import load_workbook
        wb = load_workbook(file_path, read_only=True)
        docs = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))
            if not rows:
                continue
            headers = [str(h) if h else "" for h in rows[0]]
            for row_idx, row in enumerate(rows[1:], start=2):
                parts = [f"{h}: {v}" for h, v in zip(headers, row) if v is not None]
                if parts:
                    docs.append(Document(page_content=" | ".join(parts), metadata={"source": file_path, "sheet": sheet_name, "row": row_idx}))
        wb.close()
        return docs
    except ImportError:
        logger.error("openpyxl 未安装")
        return []


def _parse_csv(file_path: str) -> List[Document]:
    import csv
    docs = []
    with open(file_path, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        rows = list(reader)
        if not rows:
            return docs
        headers = rows[0]
        for row_idx, row in enumerate(rows[1:], start=2):
            parts = [f"{h}: {v}" for h, v in zip(headers, row) if v]
            if parts:
                docs.append(Document(page_content=" | ".join(parts), metadata={"source": file_path, "row": row_idx}))
    return docs


# ============================================================
# 第三关：混合分片策略
# ============================================================

def _split_docx_by_headers(doc: Document) -> Optional[List[Document]]:
    """Word 文档标题层级分片，失败返回 None 表示回退"""
    try:
        from docx import Document as DocxDocument
        source = doc.metadata.get("source", "")
        docx_doc = DocxDocument(source)

        has_headers = any(p.style.name.startswith("Heading") for p in docx_doc.paragraphs if p.style)
        if not has_headers:
            return None

        chunks = []
        current_title = ""
        current_text = ""

        for para in docx_doc.paragraphs:
            if para.style and para.style.name.startswith("Heading"):
                if current_text.strip():
                    chunks.append(Document(page_content=f"{current_title}\n{current_text.strip()}", metadata={**doc.metadata, "header": current_title}))
                current_title = para.text.strip()
                current_text = ""
            else:
                current_text += para.text + "\n"

        if current_text.strip():
            chunks.append(Document(page_content=f"{current_title}\n{current_text.strip()}", metadata={**doc.metadata, "header": current_title}))

        # 超长二次切分
        secondary_splitter = RecursiveCharacterTextSplitter(
            chunk_size=MAX_HEADER_CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
            separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""], keep_separator=True
        )
        result = []
        for chunk in chunks:
            if len(chunk.page_content) > MAX_HEADER_CHUNK_SIZE:
                result.extend(secondary_splitter.split_documents([chunk]))
            else:
                result.append(chunk)
        return result
    except Exception as e:
        logger.warning(f"Word 标题分片失败，回退: {e}")
        return None


def split_documents(documents: List[Document]) -> List[Document]:
    """混合分片策略"""
    policy_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""], keep_separator=True
    )
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE_LONG, chunk_overlap=CHUNK_OVERLAP_LONG,
        separators=["\n\n", "\n", "。", "！", "？", "；", " ", ""], keep_separator=True
    )

    result = []
    for doc in documents:
        ext = Path(doc.metadata.get("source", "")).suffix.lower()
        if ext in (".xlsx", ".csv"):
            result.append(doc)
        elif ext == ".docx":
            header_chunks = _split_docx_by_headers(doc)
            if header_chunks is not None:
                result.extend(header_chunks)
            else:
                result.extend(policy_splitter.split_documents([doc]))
        elif ext == ".pdf":
            result.extend(policy_splitter.split_documents([doc]))
        else:
            result.extend(text_splitter.split_documents([doc]))
    return result


# ============================================================
# 第四关：Embedding + ChromaDB
# ============================================================

def get_embedding_function():
    """获取本地 embedding 函数"""
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


def _get_chroma_client():
    """获取 ChromaDB 客户端"""
    import chromadb
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def ingest_documents(file_path: str, merchant_id: str, category: str) -> Dict:
    """完整入库流程"""
    result = {"success": False, "chunks": 0, "message": "", "error": None}

    # 格式检测
    ext = detect_format(file_path)
    if not ext:
        result["error"] = f"不支持格式: {Path(file_path).suffix}"
        result["message"] = "格式不支持"
        return result

    # 解析
    try:
        documents = parse_document(file_path, ext)
        if not documents:
            result["message"] = "文档内容为空"
            return result
    except Exception as e:
        result["error"] = str(e)
        result["message"] = f"解析失败: {e}"
        return result

    # 分段
    chunks = split_documents(documents)
    if not chunks:
        result["message"] = "分段结果为空"
        return result

    # 打元数据
    for chunk in chunks:
        chunk.metadata["merchant_id"] = merchant_id
        chunk.metadata["category"] = category
        chunk.metadata["ingest_time"] = datetime.now().isoformat()

    # ChromaDB 入库
    try:
        embedding_fn = get_embedding_function()
        # 将中文品类名转换为英文
        category_en = CATEGORY_MAP.get(category, "general")
        collection_name = f"{merchant_id}_{category_en}"

        from langchain_chroma import Chroma
        Chroma.from_documents(
            documents=chunks,
            embedding=embedding_fn,
            collection_name=collection_name,
            persist_directory=str(CHROMA_DIR),
        )

        result["success"] = True
        result["chunks"] = len(chunks)
        result["message"] = f"成功入库 {len(chunks)} 个 chunk (collection: {collection_name})"
        logger.info(f"入库成功: merchant={merchant_id}, category={category}, chunks={len(chunks)}")
    except Exception as e:
        result["error"] = str(e)
        result["message"] = f"入库失败: {e}"
        logger.error(f"入库失败: {e}")

    return result


def batch_ingest_from_data(merchant_id: str = "demo_merchant") -> List[Dict]:
    """批量入库 data 目录下的示例数据"""
    results = []

    faq_dir = DATA_DIR / "faq"
    if faq_dir.exists():
        for f in faq_dir.iterdir():
            if f.is_file():
                category = f.stem.replace("_faq", "")
                if category not in CATEGORIES:
                    category = "通用"
                r = ingest_documents(str(f), merchant_id, category)
                r["file"] = f.name
                results.append(r)

    policy_dir = DATA_DIR / "policy"
    if policy_dir.exists():
        for f in policy_dir.iterdir():
            if f.is_file():
                r = ingest_documents(str(f), merchant_id, "通用")
                r["file"] = f.name
                results.append(r)

    return results


# ============================================================
# 检索
# ============================================================

def expand_query(query: str) -> str:
    """短 query 用 LLM 扩写"""
    if len(query.strip()) >= QUERY_EXPAND_MIN_LEN:
        return query

    expanded = call_llm(
        f"把以下短查询扩写成完整描述，保留原意，不超过50字，只输出扩写结果:\n\n{query}",
        temperature=TEMPERATURE_EXPAND,
        max_tokens=64,
    )
    logger.info(f"Query 扩写: '{query}' -> '{expanded}'")
    return expanded if expanded else query


def retrieve(query: str, merchant_id: str = "demo_merchant", category: str = "通用", top_k: int = DEFAULT_TOP_K) -> List[Dict]:
    """语义检索"""
    try:
        embedding_fn = get_embedding_function()
        # 将中文品类名转换为英文
        category_en = CATEGORY_MAP.get(category, "general")
        collection_name = f"{merchant_id}_{category_en}"

        from langchain_chroma import Chroma
        vectorstore = Chroma(
            collection_name=collection_name,
            embedding_function=embedding_fn,
            persist_directory=str(CHROMA_DIR),
        )

        results = vectorstore.similarity_search_with_relevance_scores(query, k=top_k)

        formatted = []
        for doc, score in results:
            formatted.append({
                "content": doc.page_content,
                "score": round(float(score), 4),
                "metadata": doc.metadata,
            })
        return formatted
    except Exception as e:
        logger.error(f"检索失败: {e}")
        return []


# ============================================================
# 入库状态管理
# ============================================================

INGEST_LOG = DATA_DIR / "ingest_log.json"


def save_ingest_log(entry: Dict):
    """保存入库记录"""
    logs = []
    if INGEST_LOG.exists():
        try:
            logs = json.loads(INGEST_LOG.read_text(encoding="utf-8"))
        except Exception:
            logs = []
    logs.append(entry)
    INGEST_LOG.write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")


def get_ingest_logs() -> List[Dict]:
    """读取入库记录"""
    if INGEST_LOG.exists():
        try:
            return json.loads(INGEST_LOG.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []
