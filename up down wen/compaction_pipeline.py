"""上下文压缩四步管线 + prompt_too_long 补救。

对应流程图：

    1. tool_result_budget   — 限制单个工具结果的长度（免费，无 LLM 调用）
    2. snip_compact         — 历史过长时裁掉中间、保留头尾（免费）
    3. micro_compact        — 按时间清除过期的工具结果（免费）
    4. compact_history      — 超过 token 预算时用 LLM 生成结构化摘要
    5. prompt_too_long      — API 拒绝后丢弃最旧消息并重试

只有第 4 步需要一次 LLM 调用，前三步都是免费的轻量整理。
本模块只依赖 `langchain-core`，可以脱离大模型/API Key 单独测试。
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Callable, Sequence

from langchain_core.messages import AIMessage, BaseMessage, SystemMessage, ToolMessage

DEFAULT_SUMMARY_PROMPT = """请把下面的对话历史压缩成一段简洁摘要，保留这些信息：
1. 用户的目标与要求
2. 涉及的文件路径、关键代码或命令
3. 已经完成的步骤与结果
4. 遇到的错误以及解决办法
5. 尚未完成、下一步要做的事

对话历史：
{history}

摘要："""

# prompt_too_long 之类错误的常见关键词（大小写不敏感）。
_OVERFLOW_KEYWORDS = (
    "context length",
    "context_length",
    "maximum context",
    "max context",
    "context window",
    "contextwindow",
    "prompt is too long",
    "prompt_too_long",
    "input is too long",
    "too many tokens",
    "token limit",
    "contextlimit",
    "exceeds the maximum",
    "maximum length",
)


@dataclass
class ContextCompactionConfig:
    """管线配置，所有字段都有可直接使用的默认值。"""

    # 1) tool_result_budget：单个工具结果超过该长度就掐头去尾保留。
    tool_result_budget: int = 6000
    budget_keep_head: int = 1500
    budget_keep_tail: int = 1500

    # 2) snip_compact：消息数超过该阈值时裁中间、保头尾。
    snip_max_messages: int = 50
    snip_keep_first: int = 3
    snip_keep_last: int = 46

    # 3) micro_compact：按时间清除过期工具结果。
    microcompact_enabled: bool = True
    microcompact_gap_minutes: int = 60
    microcompact_keep_recent: int = 5

    # 4) compact_history：token 预算与摘要后保留的最近消息数。
    compact_threshold_fraction: float = 0.8  # 模型上下文窗口的占比
    compact_threshold_tokens: int = 120_000  # 模型窗口未知时的兜底绝对值
    compact_keep_messages: int = 20
    summary_prompt: str = DEFAULT_SUMMARY_PROMPT

    # 5) prompt_too_long 补救：最多重试次数、每次丢弃的比例。
    max_ptl_retries: int = 3
    ptl_drop_ratio: float = 0.3


# --------------------------------------------------------------------------- #
# 基础工具
# --------------------------------------------------------------------------- #
def _message_text(message: BaseMessage) -> str:
    """把任意消息内容转成字符串（字符串 / 列表块都兼容）。"""
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text", "")))
                elif "text" in block:
                    parts.append(str(block["text"]))
                else:
                    parts.append(str(block))
            elif hasattr(block, "text"):
                parts.append(str(getattr(block, "text")))
            else:
                parts.append(str(block))
        return "\n".join(parts)
    return str(content)


def estimate_tokens(messages: Sequence[BaseMessage]) -> int:
    """粗略估算 token：中文按 1 字 1 token，其余按 4 字符 1 token。"""

    def _est(text: str) -> int:
        cjk = sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff")
        return cjk + (len(text) - cjk) // 4

    return sum(_est(_message_text(m)) for m in messages)


def messages_to_text(messages: Sequence[BaseMessage]) -> str:
    """把消息序列拼接成给摘要模型看的纯文本。"""
    lines: list[str] = []
    for m in messages:
        role = type(m).__name__
        lines.append(f"[{role}] {_message_text(m)}")
    return "\n".join(lines)


def _group_messages(messages: Sequence[BaseMessage]) -> list[list[BaseMessage]]:
    """按「安全单元」分组，保证 AIMessage 与其 ToolMessage 不被打散。

    一个单元要么是单条非工具消息，要么是一条带 tool_calls 的 AIMessage
    加上紧随其后、tool_call_id 能对上的所有 ToolMessage。
    """
    groups: list[list[BaseMessage]] = []
    i = 0
    while i < len(messages):
        m = messages[i]
        if isinstance(m, AIMessage) and getattr(m, "tool_calls", None):
            ids = {tc.get("id") for tc in m.tool_calls if isinstance(tc, dict)}
            j = i + 1
            while j < len(messages):
                nxt = messages[j]
                if isinstance(nxt, ToolMessage) and nxt.tool_call_id in ids:
                    j += 1
                else:
                    break
            groups.append(list(messages[i:j]))
            i = j
        else:
            groups.append([m])
            i += 1
    return groups


# --------------------------------------------------------------------------- #
# 四步管线
# --------------------------------------------------------------------------- #
def tool_result_budget(
    messages: Sequence[BaseMessage],
    max_chars: int,
    keep_head: int,
    keep_tail: int,
) -> list[BaseMessage]:
    """第 1 步：给每个工具结果设置长度上限，掐头去尾保留。"""
    out: list[BaseMessage] = []
    for m in messages:
        if isinstance(m, ToolMessage) and isinstance(m.content, str) and len(m.content) > max_chars:
            clipped = (
                m.content[:keep_head]
                + f"\n…[已截断，省略 {len(m.content) - max_chars} 字符]…\n"
                + m.content[-keep_tail:]
            )
            out.append(m.model_copy(update={"content": clipped}))
        else:
            out.append(m)
    return out


def snip_compact(
    messages: Sequence[BaseMessage],
    max_messages: int,
    keep_first: int,
    keep_last: int,
) -> list[BaseMessage]:
    """第 2 步：消息过多时裁掉中间历史，保留边界（免费）。"""
    if len(messages) <= max_messages:
        return list(messages)

    groups = _group_messages(messages)
    head: list[BaseMessage] = []
    tail: list[BaseMessage] = []

    count = 0
    for g in groups:
        if count >= keep_first:
            break
        head.extend(g)
        count += len(g)

    count = 0
    for g in reversed(groups):
        if count >= keep_last:
            break
        tail = g + tail
        count += len(g)

    return head + tail


def _tool_message_age_minutes(message: ToolMessage) -> float | None:
    """从 response_metadata / additional_kwargs 里读时间戳，返回距今分钟数。"""
    meta: dict = {}
    meta.update(message.response_metadata or {})
    meta.update(message.additional_kwargs or {})
    for key in ("created_at", "timestamp", "time"):
        value = meta.get(key)
        if value is None:
            continue
        try:
            if isinstance(value, (int, float)):
                dt = datetime.fromtimestamp(value)
            elif isinstance(value, str):
                dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            else:
                continue
            return max(0.0, (datetime.now(dt.tzinfo) - dt).total_seconds() / 60.0)
        except (ValueError, TypeError, OverflowError):
            continue
    return None


def micro_compact(
    messages: Sequence[BaseMessage],
    gap_minutes: int,
    keep_recent: int,
) -> list[BaseMessage]:
    """第 3 步：清除「时间戳显示已过期」的工具结果（免费）。

    没有时间戳的消息保持原样；最近 keep_recent 条工具结果始终保留。
    """
    out = list(messages)
    tool_indices = [i for i, m in enumerate(out) if isinstance(m, ToolMessage)]
    protected = set(tool_indices[-keep_recent:]) if keep_recent > 0 else set()

    for i in tool_indices:
        if i in protected:
            continue
        age = _tool_message_age_minutes(out[i])
        if age is not None and age > gap_minutes:
            out[i] = out[i].model_copy(update={"content": "[已清理的过期工具结果]"})
    return out


def compact_history(
    messages: Sequence[BaseMessage],
    summarize: Callable[[list[BaseMessage]], str],
    max_tokens: int,
    keep_messages: int,
) -> list[BaseMessage]:
    """第 4 步：超过 token 预算时，用 LLM 总结较早历史、保留最近消息。"""
    if estimate_tokens(messages) <= max_tokens:
        return list(messages)

    groups = _group_messages(messages)
    kept_groups: list[list[BaseMessage]] = []
    count = 0
    for g in reversed(groups):
        if count + len(g) > keep_messages and kept_groups:
            break
        kept_groups.insert(0, g)
        count += len(g)

    kept_ids = {id(g) for g in kept_groups}
    history = [m for g in groups if id(g) not in kept_ids for m in g]
    if not history:
        return list(messages)

    summary = summarize(history)
    if not isinstance(summary, str):
        summary = str(summary)
    summary = summary.strip()
    if not summary:
        return list(messages)

    kept_messages = [m for g in kept_groups for m in g]
    return [SystemMessage(content=summary)] + kept_messages


def recover_prompt_too_long(
    messages: Sequence[BaseMessage],
    drop_ratio: float,
) -> list[BaseMessage]:
    """prompt_too_long 补救：按比例丢弃最旧的消息（边界安全），准备重试。"""
    n = max(1, int(len(messages) * drop_ratio))
    groups = _group_messages(messages)
    result: list[BaseMessage] = []
    dropped = 0
    for g in groups:
        if dropped < n:
            dropped += len(g)
            continue
        result.extend(g)
    if not result:
        result = list(messages[-1:])
    return result


def run_pipeline(
    messages: Sequence[BaseMessage],
    config: ContextCompactionConfig | None = None,
    summarize: Callable[[list[BaseMessage]], str] | None = None,
    max_input_tokens: int | None = None,
) -> list[BaseMessage]:
    """把四步管线串起来，一步得到压缩后的消息列表。"""
    config = config or ContextCompactionConfig()

    msgs = tool_result_budget(
        messages, config.tool_result_budget, config.budget_keep_head, config.budget_keep_tail
    )
    msgs = snip_compact(
        msgs, config.snip_max_messages, config.snip_keep_first, config.snip_keep_last
    )
    if config.microcompact_enabled:
        msgs = micro_compact(
            msgs, config.microcompact_gap_minutes, config.microcompact_keep_recent
        )

    if summarize is not None:
        if max_input_tokens:
            budget = int(max_input_tokens * config.compact_threshold_fraction)
        else:
            budget = config.compact_threshold_tokens
        msgs = compact_history(msgs, summarize, budget, config.compact_keep_messages)

    return msgs


def is_context_overflow(exc: BaseException) -> bool:
    """判断异常是否为上下文超限（prompt_too_long 之类）。"""
    text = str(exc).lower()
    return any(keyword in text for keyword in _OVERFLOW_KEYWORDS)
