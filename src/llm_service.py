"""LLM 服务模块 - 调用 DeepSeek API（兼容 OpenAI 格式）"""
from openai import OpenAI
from src.config import OPENAI_API_KEY, OPENAI_BASE_URL, LLM_MODEL, MOCK_MODE


def call_llm(prompt: str, temperature: float = 0.6, max_tokens: int = 512) -> str:
    """调用 LLM，返回文本结果"""
    if MOCK_MODE:
        return _mock_reply(prompt)

    client = OpenAI(api_key=OPENAI_API_KEY, base_url=OPENAI_BASE_URL)
    response = client.chat.completions.create(
        model=LLM_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


def _mock_reply(prompt: str) -> str:
    """Mock 模式：根据 prompt 内容返回模拟结果"""
    prompt_lower = prompt.lower()

    if "意图" in prompt or "分类" in prompt or "intent" in prompt_lower:
        if any(kw in prompt for kw in ["退货", "换货", "退换", "运费", "保修", "发票"]):
            return '{"intent": "policy_query", "confidence": 0.85}'
        elif any(kw in prompt for kw in ["快充", "电池", "屏幕", "摄像头", "NFC", "内存", "配置", "参数", "颜色", "尺寸"]):
            return '{"intent": "product_query", "confidence": 0.9}'
        elif any(kw in prompt for kw in ["发货", "配送", "到货", "快递", "物流"]):
            return '{"intent": "logistics_query", "confidence": 0.8}'
        elif any(kw in prompt for kw in ["你好", "谢谢", "嗨"]):
            return '{"intent": "chitchat", "confidence": 0.95}'
        elif any(kw in prompt for kw in ["投诉", "差评", "纠纷"]):
            return '{"intent": "complaint", "confidence": 0.8}'
        elif any(kw in prompt for kw in ["人工", "真人"]):
            return '{"intent": "human_service", "confidence": 0.95}'
        else:
            return '{"intent": "unknown", "confidence": 0.3}'

    if "扩写" in prompt or "扩" in prompt:
        return "商品退换货的政策和条件是什么"

    # 默认回复
    return "您好，我是智能客服助手。请问有什么可以帮到您的？"
