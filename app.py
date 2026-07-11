"""Streamlit 智能客服系统 - 对话 + 后台管理"""

import streamlit as st
import json
from datetime import datetime

from src.config import MOCK_MODE, CATEGORIES, DATA_DIR, OPENAI_BASE_URL, LLM_MODEL
from src.agent import CustomerServiceAgent
from src.knowledge_base import ingest_documents, batch_ingest_from_data, save_ingest_log, get_ingest_logs


# ============================================================
# 辅助函数/常量（放在页面逻辑之前，避免前向引用）
# ============================================================

HISTORY_DIR = DATA_DIR / "chat_history"

INTENT_LABELS = {
    "product_query": "商品规格查询",
    "policy_query": "政策咨询",
    "logistics_query": "物流查询",
    "complaint": "投诉/差评",
    "chitchat": "闲聊/问候",
    "human_service": "要求转人工",
    "unknown": "无法识别",
}


def _save_chat_log(merchant_id: str, user_query: str, result: dict):
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    today = datetime.now().strftime("%Y-%m-%d")
    log_file = HISTORY_DIR / f"{merchant_id}_{today}.json"

    entry = {
        "timestamp": datetime.now().isoformat(),
        "user_query": user_query,
        "reply": result["reply"],
        "intent": result["intent"],
        "confidence": result["intent_confidence"],
        "need_human": result["need_human"],
    }

    logs = []
    if log_file.exists():
        try:
            logs = json.loads(log_file.read_text(encoding="utf-8"))
        except Exception:
            logs = []
    logs.append(entry)
    log_file.write_text(json.dumps(logs, ensure_ascii=False, indent=2), encoding="utf-8")


def _load_all_chat_logs(merchant_id: str) -> list:
    all_logs = []
    if HISTORY_DIR.exists():
        for f in HISTORY_DIR.glob(f"{merchant_id}_*.json"):
            try:
                logs = json.loads(f.read_text(encoding="utf-8"))
                all_logs.extend(logs)
            except Exception:
                pass
    return all_logs


# ============================================================
# 页面配置
# ============================================================
st.set_page_config(
    page_title="智能客服系统",
    page_icon="🤖",
    layout="wide",
)

# ============================================================
# 初始化 session_state
# ============================================================
if "agent" not in st.session_state:
    st.session_state.agent = CustomerServiceAgent("demo_merchant")
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []
if "merchant_id" not in st.session_state:
    st.session_state.merchant_id = "demo_merchant"
if "kb_initialized" not in st.session_state:
    st.session_state.kb_initialized = False

# ============================================================
# 侧边栏
# ============================================================
st.sidebar.title("🤖 智能客服系统")
st.sidebar.markdown("---")

if MOCK_MODE:
    st.sidebar.warning("⚠️ Mock 模式 - 请配置 .env 中的 API Key")

merchant_id = st.sidebar.text_input("商家ID", value=st.session_state.merchant_id)
st.session_state.merchant_id = merchant_id

page = st.sidebar.radio(
    "功能导航",
    ["🤖 客服对话", "📤 文档上传", "📊 统计看板", "⚙️ 系统配置"],
    index=0,
)

st.sidebar.markdown("---")
st.sidebar.info("DeepSeek LLM + LangGraph + ChromaDB")


# ============================================================
# 页面 1：客服对话
# ============================================================
if page == "🤖 客服对话":
    st.header("🤖 智能客服对话")
    st.markdown("模拟买家咨询，AI Agent 自动识别意图、检索知识库、生成回复。")

    # 重置按钮
    col_reset1, col_reset2 = st.columns([1, 5])
    with col_reset1:
        if st.button("🔄 重置对话"):
            st.session_state.agent.reset()
            st.session_state.chat_messages = []
            st.rerun()

    # 展示对话历史
    for msg in st.session_state.chat_messages:
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])
            if role == "assistant" and msg.get("extra"):
                extra = msg["extra"]
                with st.expander("查看 Agent 处理详情"):
                    st.markdown(f"**意图**: {extra.get('intent', '-')} (置信度: {extra.get('confidence', 0):.2f})")
                    st.markdown(f"**品类**: {extra.get('category', '-')}")
                    st.markdown(f"**转人工**: {'是' if extra.get('need_human') else '否'}")
                    if extra.get("retrieved_docs"):
                        st.markdown(f"**检索到 {len(extra['retrieved_docs'])} 条文档**")
                        for i, doc in enumerate(extra["retrieved_docs"][:3]):
                            st.markdown(f"  - [{i+1}] score={doc['score']} | {doc['content'][:80]}...")
                    if extra.get("expanded_query"):
                        st.markdown(f"**Query 扩写**: {extra.get('expanded_query')}")

    # 输入框
    if prompt := st.chat_input("输入买家咨询内容..."):
        st.session_state.chat_messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Agent 正在处理..."):
                # 确保 Agent merchant_id 同步
                if st.session_state.agent.merchant_id != merchant_id:
                    st.session_state.agent = CustomerServiceAgent(merchant_id)

                result = st.session_state.agent.chat(prompt)
                reply = result["reply"]

                st.markdown(reply)

                extra = {
                    "intent": result["intent"],
                    "confidence": result["intent_confidence"],
                    "need_human": result["need_human"],
                    "retrieved_docs": result.get("retrieved_docs", []),
                    "expanded_query": result.get("expanded_query", ""),
                    "category": result.get("category", "通用"),
                }

                with st.expander("查看 Agent 处理详情"):
                    st.markdown(f"**意图**: {extra['intent']} (置信度: {extra['confidence']:.2f})")
                    st.markdown(f"**品类**: {extra['category']}")
                    st.markdown(f"**转人工**: {'是' if extra['need_human'] else '否'}")
                    if extra["retrieved_docs"]:
                        st.markdown(f"**检索到 {len(extra['retrieved_docs'])} 条文档**")
                        for i, doc in enumerate(extra["retrieved_docs"][:3]):
                            st.markdown(f"  - [{i+1}] score={doc['score']} | {doc['content'][:80]}...")
                    if extra.get("expanded_query"):
                        st.markdown(f"**Query 扩写**: {extra['expanded_query']}")

                # 保存对话记录
                _save_chat_log(merchant_id, prompt, result)

                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": reply,
                    "extra": extra,
                })


# ============================================================
# 页面 2：文档上传
# ============================================================
elif page == "📤 文档上传":
    st.header("📤 知识库文档上传")
    st.markdown("""
    上传 FAQ、商品说明、退换货政策等文档，系统自动解析、混合分片、向量化入库。
    支持格式：**txt / pdf / docx / xlsx / csv**
    """)

    # 初始化知识库按钮
    if not st.session_state.kb_initialized:
        st.info("首次使用请先点击「初始化知识库」导入示例数据。")
        if st.button("🚀 初始化知识库（导入示例数据）", type="primary"):
            with st.spinner("正在导入示例数据..."):
                results = batch_ingest_from_data(merchant_id)
                for r in results:
                    save_ingest_log(r)
                    if r["success"]:
                        st.success(f"[OK] {r.get('file', '?')}: {r['message']}")
                    else:
                        st.error(f"[FAIL] {r.get('file', '?')}: {r['message']}")
                st.session_state.kb_initialized = True
                st.balloons()
                st.rerun()

    # 品类选择
    category = st.selectbox("选择文档品类", CATEGORIES, help="不同品类存入不同 collection")

    # 文件上传
    uploaded_file = st.file_uploader(
        "拖拽或点击上传文件",
        type=["txt", "pdf", "docx", "xlsx", "csv"],
    )

    if uploaded_file is not None:
        st.success(f"已选择: {uploaded_file.name} ({uploaded_file.size / 1024:.1f} KB)")

        if st.button("📤 开始入库", type="primary"):
            with st.spinner("正在解析、分段、向量化入库..."):
                # 保存到临时目录
                upload_dir = DATA_DIR / "uploads" / merchant_id
                upload_dir.mkdir(parents=True, exist_ok=True)
                file_path = upload_dir / uploaded_file.name

                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getvalue())

                result = ingest_documents(str(file_path), merchant_id, category)
                save_ingest_log(result)

                if result["success"]:
                    st.success(f"[OK] {result['message']}")
                    st.balloons()
                else:
                    st.error(f"[FAIL] {result['message']}")

    # 入库历史
    st.markdown("---")
    st.subheader("📁 入库记录")
    logs = get_ingest_logs()
    if logs:
        for log in logs[-10:]:
            status = "[OK]" if log.get("success") else "[FAIL]"
            st.markdown(f"- {status} {log.get('file', '?')} | {log.get('message', '')}")
    else:
        st.info("暂无入库记录")

    # 数据目录说明
    st.markdown("---")
    st.subheader("📂 数据目录结构")
    st.code("""
    data/
    ├── faq/        # FAQ 文档（按品类命名）
    ├── policy/     # 政策文档
    ├── uploads/    # 上传的文件
    └── chat_history/  # 对话记录
    chroma_db/      # ChromaDB 向量库（本地持久化）
    """)


# ============================================================
# 页面 3：统计看板
# ============================================================
elif page == "📊 统计看板":
    st.header("📊 统计看板")

    all_logs = _load_all_chat_logs(merchant_id)

    if all_logs:
        total = len(all_logs)
        human_count = sum(1 for l in all_logs if l.get("need_human"))
        intent_counts = {}
        for l in all_logs:
            intent = l.get("intent", "unknown")
            intent_counts[intent] = intent_counts.get(intent, 0) + 1

        col1, col2, col3 = st.columns(3)
        col1.metric("总对话数", total)
        col2.metric("转人工次数", human_count)
        col3.metric("转人工率", f"{human_count/total*100:.1f}%" if total else "N/A")

        st.markdown("---")
        st.subheader("意图分布")
        for intent, count in sorted(intent_counts.items(), key=lambda x: x[1], reverse=True):
            label = INTENT_LABELS.get(intent, intent)
            st.markdown(f"- **{label}**: {count} 次")

        st.markdown("---")
        st.subheader("最近对话记录")
        for log in all_logs[-10:]:
            need_human = log.get("need_human", False)
            tag = "[转人工]" if need_human else "[已回复]"
            st.markdown(f"- {tag} 意图={log.get('intent', '-')} | 买家: {log.get('user_query', '')[:30]}... | 客服: {log.get('reply', '')[:30]}...")
    else:
        st.info("暂无对话记录，先去客服对话页测试吧！")


# ============================================================
# 页面 4：系统配置
# ============================================================
elif page == "⚙️ 系统配置":
    st.header("⚙️ 系统配置")

    st.subheader("API 配置")
    col1, col2 = st.columns(2)
    with col1:
        st.text_input("API 地址", value=OPENAI_BASE_URL, disabled=True)
    with col2:
        st.text_input("模型", value=LLM_MODEL, disabled=True)

    if MOCK_MODE:
        st.warning("⚠️ Mock 模式 - 请配置 .env 中的 OPENAI_API_KEY")
    else:
        st.success("API Key 已配置，使用真实 LLM 服务")

    st.subheader("技术架构")
    st.markdown("""
    - **LLM**: DeepSeek-V3 (deepseek-chat)，兼容 OpenAI 格式
    - **向量库**: ChromaDB（本地持久化，无需 PostgreSQL）
    - **Embedding**: bge-small-zh-v1.5（本地部署）
    - **Agent**: LangGraph StateGraph（意图分类 -> 条件路由 -> 检索 -> 生成）
    - **分片策略**: 混合分片（Word标题分片 + TXT固定长度 + FAQ问答对）
    - **检索**: top-k=5（对照实验验证最优值）
    """)

    st.subheader("数据统计")
    all_logs = _load_all_chat_logs(merchant_id)
    kb_logs = get_ingest_logs()
    stat1, stat2, stat3 = st.columns(3)
    stat1.metric("对话总数", len(all_logs))
    stat2.metric("入库文档数", len(kb_logs))
    stat3.metric("总 chunk 数", sum(l.get("chunks", 0) for l in kb_logs if l.get("success")))
