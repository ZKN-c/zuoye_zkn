"""LangChain 模型封装层：把"模型调用"和"HTTP 接口"解耦。

这里保留你 test1/test2/test3 里的用法（ChatOpenAI + 消息列表），
只是换成异步版本，方便 FastAPI 并发处理请求。
"""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from .config import settings

# 按 temperature 缓存实例，避免每个请求都重新建对象
_llm_cache: dict[float, ChatOpenAI] = {}


def build_llm(temperature: float | None = None) -> ChatOpenAI:
    """构造（或复用）一个 ChatOpenAI 客户端。"""
    t = settings.temperature if temperature is None else temperature
    if t in _llm_cache:
        return _llm_cache[t]

    # enable_thinking 是千问系（qianwen）才认的开关，换其他服务商时不要带，否则可能报参数错误
    extra = {"enable_thinking": False} if "qianwen" in settings.base_url else {}

    llm = ChatOpenAI(
        model=settings.model_name,
        api_key=settings.api_key,          # 等价于你原来的 api_key=...
        base_url=settings.base_url,        # 等价于你原来的 base_url=...
        temperature=t,
        top_p=settings.top_p,
        max_tokens=settings.max_tokens,
        timeout=settings.timeout,
        max_retries=2,                     # 网络抖动自动重试 2 次
        extra_body=extra,
    )
    _llm_cache[t] = llm
    return llm


def _chunk_text(content) -> str:
    """有些服务端会把 content 返回成分段列表，这里统一转成字符串。"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") if isinstance(part, dict) else str(part) for part in content
        )
    return "" if content is None else str(content)


def build_messages(
    user_text: str,
    history: list[dict] | None = None,
    system_prompt: str | None = None,
) -> list:
    """拼成本次的完整消息列表：system + 历史 + 本轮用户输入。"""
    msgs = [SystemMessage(content=system_prompt or settings.system_prompt)]
    for m in history or []:
        if m["role"] == "assistant":
            msgs.append(AIMessage(content=m["content"]))
        elif m["role"] == "user":
            msgs.append(HumanMessage(content=m["content"]))
        # system 角色存的历史直接跳过，避免和顶部人设打架
    msgs.append(HumanMessage(content=user_text))
    return msgs


async def chat_once(messages: list, temperature: float | None = None) -> tuple[str, dict | None]:
    """一次性返回完整回答（非流式）。"""
    llm = build_llm(temperature)
    resp = await llm.ainvoke(messages)
    usage = getattr(resp, "usage_metadata", None)
    return _chunk_text(resp.content), usage


async def chat_stream(messages: list, temperature: float | None = None):
    """流式逐字返回。使用 async for 拿到每个增量 chunk。"""
    llm = build_llm(temperature)
    async for chunk in llm.astream(messages):
        text = _chunk_text(chunk.content)
        if text:
            yield text
