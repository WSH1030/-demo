"""配置管理模块"""
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHROMA_DIR = PROJECT_ROOT / "chroma_db"

# LLM 配置（DeepSeek，兼容 OpenAI 格式）
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL", "https://api.deepseek.com/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-chat")

# Embedding 模型
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")

# 分片配置
CHUNK_SIZE = 300
CHUNK_OVERLAP = 50
CHUNK_SIZE_LONG = 500
CHUNK_OVERLAP_LONG = 100
MAX_HEADER_CHUNK_SIZE = 300

# 检索配置
DEFAULT_TOP_K = 5
QUERY_EXPAND_MIN_LEN = 6

# Agent 配置
INTENT_CONFIDENCE_THRESHOLD = 0.6
MAX_HISTORY_ROUNDS = 8

# Temperature
TEMPERATURE_INTENT = 0.0
TEMPERATURE_EXPAND = 0.3
TEMPERATURE_REPLY = 0.6
TEMPERATURE_FALLBACK = 0.0

# Mock 模式（无 API Key 时自动切换）
MOCK_MODE = not OPENAI_API_KEY or OPENAI_API_KEY.startswith("sk-xxxx")

# 品类
CATEGORIES = ["手机", "电脑", "服装", "食品", "通用"]

# 品类名称映射（中文 -> 英文，用于 ChromaDB collection 命名）
CATEGORY_MAP = {
    "手机": "mobile",
    "电脑": "computer",
    "服装": "clothing",
    "食品": "food",
    "通用": "general"
}
