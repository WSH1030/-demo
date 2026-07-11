"""
客服 Agent - LangGraph 工作流
=====================================
流程：意图分类 -> 条件路由 -> query扩写 -> 检索 -> 生成回复 -> 更新历史
兜底：置信度低/检索空 -> 转人工
"""

import json
import logging
from typing import Dict, Literal, List, Annotated, TypedDict
from operator import add

from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from langchain_core.messages import HumanMessage, AIMessage

from src.config import (
    INTENT_CONFIDENCE_THRESHOLD, TEMPERATURE_INTENT,
    TEMPERATURE_REPLY, TEMPERATURE_FALLBACK, DEFAULT_TOP_K, MAX_HISTORY_ROUNDS,
    MOCK_MODE,
)
from src.llm_service import call_llm
from src.knowledge_base import retrieve, expand_query

logger = logging.getLogger(__name__)

# ============================================================
# State 定义
# ============================================================

INTENT_LABELS = {
    "product_query": "商品规格查询",
    "policy_query": "政策咨询",
    "logistics_query": "物流查询",
    "complaint": "投诉/差评",
    "chitchat": "闲聊/问候",
    "human_service": "要求转人工",
    "unknown": "无法识别",
}


class ConversationState(TypedDict):
    """对话状态容器"""
    messages: Annotated[List, add_messages]
    merchant_id: str
    user_query: str
    category: str
    intent: str
    intent_confidence: float
    expanded_query: str
    retrieved_docs: List
    reply: str
    need_human: bool
    history_summary: str
    turn_count: int


def create_initial_state(merchant_id: str, user_query: str) -> Dict:
    return {
        "messages": [],
        "merchant_id": merchant_id,
        "user_query": user_query,
        "category": "通用",
        "intent": "",
        "intent_confidence": 0.0,
        "expanded_query": "",
        "retrieved_docs": [],
        "reply": "",
        "need_human": False,
        "history_summary": "",
        "turn_count": 1,
    }


# ============================================================
# 节点 1：意图分类
# ============================================================

def classify_intent_node(state: Dict) -> Dict:
    query = state["user_query"]
    history = state.get("history_summary", "")

    prompt = f"""你是一个客服意图分类器。根据买家咨询判断意图类别。

可选类别：
- product_query: 商品规格查询（参数、功能、颜色、尺寸）
- policy_query: 政策咨询（退换货、保修、运费、发票）
- logistics_query: 物流查询（发货、配送、到货时间）
- complaint: 投诉、差评、纠纷
- chitchat: 闲聊、问候、感谢
- human_service: 买家明确要求转人工

请以JSON返回: {{"intent": "类别名", "confidence": 0.0到1.0}}

只返回JSON，不加其他文字。

买家咨询: {query}
对话历史摘要: {history or '（无）'}"""

    try:
        response = call_llm(prompt, temperature=TEMPERATURE_INTENT, max_tokens=64)
        result = json.loads(response.strip())
        intent = result.get("intent", "unknown")
        confidence = float(result.get("confidence", 0.0))

        if intent not in INTENT_LABELS:
            intent = "unknown"
            confidence = 0.0

        logger.info(f"意图分类: query='{query}', intent={intent}, confidence={confidence}")
        return {"intent": intent, "intent_confidence": confidence}
    except Exception as e:
        logger.error(f"意图分类失败: {e}")
        return {"intent": "unknown", "intent_confidence": 0.0}


# ============================================================
# 节点 2：Query 扩写 + 品类推断
# ============================================================

def expand_query_node(state: Dict) -> Dict:
    query = state["user_query"]
    intent = state.get("intent", "")

    # 根据意图推断品类
    if intent == "product_query":
        if any(kw in query for kw in ["手机", "充电", "电池", "屏幕", "摄像头", "NFC"]):
            category = "手机"
        elif any(kw in query for kw in ["电脑", "笔记本", "键盘", "显卡", "内存"]):
            category = "电脑"
        else:
            category = "通用"
    else:
        category = "通用"

    expanded = expand_query(query)
    return {"expanded_query": expanded, "category": category}


# ============================================================
# 节点 3：检索
# ============================================================

def retrieve_docs_node(state: Dict) -> Dict:
    query = state.get("expanded_query") or state["user_query"]
    category = state.get("category", "通用")
    merchant_id = state["merchant_id"]

    try:
        docs = retrieve(query, merchant_id, category, DEFAULT_TOP_K)
        logger.info(f"检索完成: 找到 {len(docs)} 条结果")
        return {"retrieved_docs": docs}
    except Exception as e:
        logger.error(f"检索失败: {e}")
        return {"retrieved_docs": []}


# ============================================================
# 节点 4：生成回复
# ============================================================

def generate_reply_node(state: Dict) -> Dict:
    query = state["user_query"]
    docs = state.get("retrieved_docs", [])
    history = state.get("history_summary", "")

    if docs:
        context = "\n\n".join(f"[文档{i+1}] (相关度: {d['score']})\n{d['content']}" for i, d in enumerate(docs))
    else:
        context = "(未检索到相关文档)"

    prompt = f"""你是一个专业的购物平台客服助手。根据检索到的知识库内容回答买家问题。

要求：
1. 只基于检索内容回答，不编造信息
2. 检索内容不足以回答时，如实告知并建议联系人工客服
3. 语气友好简洁，中文回答
4. 涉及退换货政策时提醒买家保留凭证

知识库内容:
{context}

对话历史摘要: {history or '(无)'}

买家问题: {query}"""

    try:
        reply = call_llm(prompt, temperature=TEMPERATURE_REPLY, max_tokens=512)
        logger.info(f"生成回复: len={len(reply)}")
        return {"reply": reply}
    except Exception as e:
        logger.error(f"生成回复失败: {e}")
        return {"reply": "抱歉，系统暂时无法处理，已为您转接人工客服。", "need_human": True}


# ============================================================
# 节点 5：转人工兜底
# ============================================================

def fallback_to_human_node(state: Dict) -> Dict:
    intent = state.get("intent", "unknown")
    confidence = state.get("intent_confidence", 0.0)
    docs = state.get("retrieved_docs", [])

    reasons = []
    if confidence < INTENT_CONFIDENCE_THRESHOLD:
        reasons.append(f"意图置信度较低({confidence:.2f})")
    if not docs:
        reasons.append("未检索到相关知识库内容")
    if intent == "unknown":
        reasons.append("无法识别买家意图")

    reason_text = "; ".join(reasons) or "触发兜底策略"
    reply = f"您好，您的问题我需要更详细信息才能帮到您，已为您转接人工客服，请稍等。\n(转接原因: {reason_text})"

    logger.info(f"转人工: intent={intent}, confidence={confidence}")
    return {"reply": reply, "need_human": True}


# ============================================================
# 闲聊节点
# ============================================================

def chitchat_node(state: Dict) -> Dict:
    query = state["user_query"]
    prompt = f"你是友好的客服助手。买家在闲聊或问候，请简短友好回应并引导买家提出具体问题。\n买家: {query}"

    try:
        reply = call_llm(prompt, temperature=TEMPERATURE_REPLY, max_tokens=128)
        return {"reply": reply}
    except Exception:
        return {"reply": "您好！请问有什么可以帮到您的吗？"}


# ============================================================
# 节点 6：更新对话历史
# ============================================================

def update_history_node(state: Dict) -> Dict:
    messages = state.get("messages", []).copy()
    messages.append(HumanMessage(content=state["user_query"]))
    messages.append(AIMessage(content=state["reply"]))

    max_messages = MAX_HISTORY_ROUNDS * 2
    new_summary = state.get("history_summary", "")

    if len(messages) > max_messages:
        discarded = messages[:-max_messages]
        keep = messages[-max_messages:]
        new_summary = _summarize_history(discarded, new_summary)
        messages = keep

    turn_count = state.get("turn_count", 1) + 1
    return {"messages": messages, "turn_count": turn_count, "history_summary": new_summary}


def _summarize_history(discarded_messages: list, existing_summary: str) -> str:
    lines = []
    for msg in discarded_messages:
        role = "买家" if isinstance(msg, HumanMessage) else "客服"
        lines.append(f"{role}: {msg.content}")
    conversation = "\n".join(lines)

    if not conversation.strip():
        return existing_summary

    prompt = f"""把客服对话压缩成简短摘要，保留关键信息(商品名、订单号、核心诉求、处理进度)。
已有摘要: {existing_summary or '(无)'}

新对话:
{conversation}

只输出摘要，200字以内。"""

    try:
        return call_llm(prompt, temperature=TEMPERATURE_FALLBACK, max_tokens=256)
    except Exception:
        return existing_summary


# ============================================================
# 条件路由
# ============================================================

def route_after_intent(state: Dict) -> str:
    intent = state.get("intent", "unknown")
    confidence = state.get("intent_confidence", 0.0)

    if confidence < INTENT_CONFIDENCE_THRESHOLD:
        return "fallback"
    if intent == "human_service":
        return "fallback"
    if intent == "chitchat":
        return "chitchat"
    return "expand"


def route_after_retrieve(state: Dict) -> str:
    docs = state.get("retrieved_docs", [])
    if not docs:
        return "fallback"
    return "generate"


# ============================================================
# 构建图
# ============================================================

def build_graph():
    graph = StateGraph(ConversationState)

    graph.add_node("classify_intent", classify_intent_node)
    graph.add_node("expand_query", expand_query_node)
    graph.add_node("retrieve", retrieve_docs_node)
    graph.add_node("generate_reply", generate_reply_node)
    graph.add_node("fallback", fallback_to_human_node)
    graph.add_node("chitchat", chitchat_node)
    graph.add_node("update_history", update_history_node)

    graph.set_entry_point("classify_intent")

    graph.add_conditional_edges("classify_intent", route_after_intent, {
        "fallback": "fallback",
        "chitchat": "chitchat",
        "expand": "expand_query",
    })

    graph.add_edge("expand_query", "retrieve")
    graph.add_conditional_edges("retrieve", route_after_retrieve, {
        "generate": "generate_reply",
        "fallback": "fallback",
    })
    graph.add_edge("generate_reply", "update_history")
    graph.add_edge("chitchat", "update_history")
    graph.add_edge("fallback", "update_history")
    graph.add_edge("update_history", END)

    return graph.compile()


# ============================================================
# Agent 对话引擎
# ============================================================

class CustomerServiceAgent:
    def __init__(self, merchant_id: str = "demo_merchant"):
        self.merchant_id = merchant_id
        self.graph = build_graph()
        self._messages = []
        self._history_summary = ""

    def chat(self, user_query: str) -> dict:
        state = create_initial_state(self.merchant_id, user_query)
        state["messages"] = self._messages.copy()
        state["history_summary"] = self._history_summary

        result = self.graph.invoke(state)

        self._messages = result.get("messages", [])
        self._history_summary = result.get("history_summary", "")

        return {
            "reply": result.get("reply", ""),
            "intent": result.get("intent", ""),
            "intent_confidence": result.get("intent_confidence", 0.0),
            "need_human": result.get("need_human", False),
            "retrieved_docs": result.get("retrieved_docs", []),
            "expanded_query": result.get("expanded_query", ""),
            "category": result.get("category", "通用"),
            "turn_count": result.get("turn_count", 1),
        }

    def reset(self):
        self._messages = []
        self._history_summary = ""
