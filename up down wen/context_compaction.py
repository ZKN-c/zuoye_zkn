"""把 compaction_pipeline 包装成 LangChain v1 的 AgentMiddleware。

用法：

    from langchain.agents import create_agent
    from langchain.chat_models import init_chat_model

    from context_compaction import ContextCompactionMiddleware, ContextCompactionConfig

    model = init_chat_model("openai:gpt-4o")   # 换成你自己的模型

    agent = create_agent(
        model=model,
        tools=[...],
        middleware=[ContextCompactionMiddleware()],
    )

运行 `agent.invoke({"messages": [("human", "重构 auth 模块")]})` 时，
每次调用模型前都会先跑一遍四步压缩；若 API 返回 prompt_too_long，
会自动丢弃最旧消息并重试。
"""

from __future__ import annotations

import asyncio
from typing import Callable

from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import HumanMessage

from compaction_pipeline import (
    ContextCompactionConfig,
    is_context_overflow,
    messages_to_text,
    recover_prompt_too_long,
    run_pipeline,
)


class ContextCompactionMiddleware(AgentMiddleware):
    """上下文压缩中间件：模型调用前整理，超限后补救重试。"""

    def __init__(
        self,
        config: ContextCompactionConfig | None = None,
        summarizer: Callable | None = None,
    ) -> None:
        """`summarizer` 可选，用于生成历史摘要；不传则复用主模型。"""
        super().__init__()
        self.config = config or ContextCompactionConfig()
        self._summarizer = summarizer

    # -- 摘要 -------------------------------------------------------------- #
    def _summarize(self, request, history) -> str:
        model = self._summarizer or request.model
        prompt = self.config.summary_prompt.format(history=messages_to_text(history))
        response = model.invoke([HumanMessage(content=prompt)])
        content = response.content
        return content if isinstance(content, str) else str(content)

    # -- 压缩 -------------------------------------------------------------- #
    def _compact(self, request):
        max_input_tokens = getattr(request.model, "max_input_tokens", None)
        return request.override(
            messages=run_pipeline(
                request.messages,
                self.config,
                summarize=lambda history: self._summarize(request, history),
                max_input_tokens=max_input_tokens,
            )
        )

    # -- 重试 -------------------------------------------------------------- #
    def _recover(self, request):
        return request.override(
            messages=recover_prompt_too_long(request.messages, self.config.ptl_drop_ratio)
        )

    def wrap_model_call(self, request, handler):
        request = self._compact(request)
        for attempt in range(self.config.max_ptl_retries + 1):
            try:
                return handler(request)
            except Exception as exc:  # noqa: BLE001
                if not is_context_overflow(exc) or attempt >= self.config.max_ptl_retries:
                    raise
                request = self._recover(request)
        raise RuntimeError("unreachable")  # pragma: no cover

    async def awrap_model_call(self, request, handler):
        # 四步压缩里的摘要调用是同步的，放进线程避免阻塞事件循环。
        request = await asyncio.to_thread(self._compact, request)
        for attempt in range(self.config.max_ptl_retries + 1):
            try:
                return await handler(request)
            except Exception as exc:  # noqa: BLE001
                if not is_context_overflow(exc) or attempt >= self.config.max_ptl_retries:
                    raise
                request = self._recover(request)
        raise RuntimeError("unreachable")  # pragma: no cover
