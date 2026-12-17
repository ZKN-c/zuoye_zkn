"""脱离大模型/API Key 就能跑的四步压缩演示。

只依赖 `langchain-core`（已安装），用假消息模拟一个长会话，
打印每一步压缩前后的 token 估算，验证管线确实在缩上下文。
"""

from datetime import datetime, timedelta, timezone

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from compaction_pipeline import (
    ContextCompactionConfig,
    compact_history,
    estimate_tokens,
    is_context_overflow,
    micro_compact,
    recover_prompt_too_long,
    run_pipeline,
    snip_compact,
    tool_result_budget,
)


def _tool_round(i: int, content: str, minutes_ago: int | None = None) -> list:
    """构造「AI 调用工具 -> 工具返回」的一轮消息。"""
    call_id = f"call_{i}"
    ai = AIMessage(content="", tool_calls=[{"name": "read_file", "args": {"path": f"f{i}.py"}, "id": call_id, "type": "tool_call"}])
    meta = {}
    if minutes_ago is not None:
        meta = {"created_at": (datetime.now(timezone.utc) - timedelta(minutes=minutes_ago)).isoformat()}
    tool = ToolMessage(content=content, tool_call_id=call_id, name="read_file", response_metadata=meta)
    return [ai, tool]


def build_history() -> list:
    messages = [HumanMessage(content="请帮我重构 auth 模块，先读相关文件再改。")]
    big = "import os\n" + "def login(user):\n    return user\n" * 400  # 一条很长的工具结果
    for i in range(8):
        messages.extend(_tool_round(i, big, minutes_ago=(8 - i) * 20))
    messages.append(HumanMessage(content="继续，看看还有什么要改的。"))
    return messages


def main() -> None:
    history = build_history()
    config = ContextCompactionConfig()

    print("=" * 64)
    print(f"初始消息数: {len(history)}  初始 token 估算: {estimate_tokens(history)}")
    print("=" * 64)

    after_budget = tool_result_budget(
        history, config.tool_result_budget, config.budget_keep_head, config.budget_keep_tail
    )
    print(f"[1] tool_result_budget -> {estimate_tokens(after_budget)} tokens")

    after_snip = snip_compact(
        after_budget, config.snip_max_messages, config.snip_keep_first, config.snip_keep_last
    )
    print(f"[2] snip_compact       -> {estimate_tokens(after_snip)} tokens  ({len(after_snip)} 条消息)")

    after_micro = micro_compact(
        after_snip, config.microcompact_gap_minutes, config.microcompact_keep_recent
    )
    print(f"[3] micro_compact      -> {estimate_tokens(after_micro)} tokens")

    fake_summary = "用户要重构 auth 模块；已读取 f0.py~f7.py 共 8 个文件；下一步是修改登录逻辑并补单元测试。"
    after_summary = compact_history(
        after_micro, lambda _h: fake_summary, 2000, keep_messages=4
    )
    print(f"[4] compact_history    -> {estimate_tokens(after_summary)} tokens  ({len(after_summary)} 条消息)")

    demo_config = ContextCompactionConfig(compact_keep_messages=4)
    final = run_pipeline(history, demo_config, summarize=lambda _h: fake_summary, max_input_tokens=3000)
    print("=" * 64)
    print(f"最终 pipeline        -> {estimate_tokens(final)} tokens  ({len(final)} 条消息)")
    print(f"压缩率: {100 - estimate_tokens(final) * 100 // estimate_tokens(history)}%")

    print("\n--- prompt_too_long 补救 ---")
    print("is_context_overflow('This model's maximum context length is 4096 tokens') =",
          is_context_overflow(Exception("This model's maximum context length is 4096 tokens")))
    recovered = recover_prompt_too_long(history, 0.3)
    print(f"recover 后消息数: {len(history)} -> {len(recovered)}")


if __name__ == "__main__":
    main()
