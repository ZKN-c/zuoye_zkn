# 上下文压缩中间件（LangChain）

按照流程图「上下文压缩：四步管线 + API 拒绝后的补救」实现，核心逻辑只依赖
`langchain-core`，中间件用 LangChain v1 的 `AgentMiddleware` 接入 `create_agent`。

## 文件

| 文件 | 作用 |
| --- | --- |
| `compaction_pipeline.py` | 四步压缩的纯函数实现，不依赖大模型，可单独测试 |
| `context_compaction.py` | 把管线包装成 `ContextCompactionMiddleware` |
| `demo_compaction.py` | 无 API Key 的可运行演示 |
| `README.md` | 本说明 |

## 四步管线

| 步骤 | 名称 | 动作 | 是否调用 LLM |
| --- | --- | --- | --- |
| 1 | `tool_result_budget` | 单个工具结果超过长度上限就掐头去尾 | 免费 |
| 2 | `snip_compact` | 消息数超过阈值后裁掉中间、保留头尾 | 免费 |
| 3 | `micro_compact` | 按时间戳清除过期工具结果 | 免费 |
| 4 | `compact_history` | 超过 token 预算后用 LLM 生成结构化摘要 | 1 次 LLM |
| 5 | `prompt_too_long` | API 返回超限错误时丢弃最旧消息并重试 | 免费 |

前三步每次调用模型前都会跑，只有第 4 步在超过阈值时才触发 LLM 摘要。

## 快速开始

### 1. 先看纯管线效果（无需安装任何东西）

```bash
python demo_compaction.py
```

会打印每一步的 token 估算和最终压缩率，例如：

```
初始消息数: 18  初始 token 估算: 26444
[1] tool_result_budget -> 6108 tokens
[2] snip_compact       -> 6108 tokens
[3] micro_compact      -> 3858 tokens
[4] compact_history    -> 807 tokens
最终 pipeline        -> 807 tokens
压缩率: 97%
```

### 2. 接入 Agent（需要安装 langchain 和你的模型 Provider）

```bash
pip install langchain langchain-openai   # 或 langchain-anthropic 等
```

```python
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model

from context_compaction import ContextCompactionMiddleware, ContextCompactionConfig

model = init_chat_model("openai:gpt-4o")  # 换成你自己的模型

agent = create_agent(
    model=model,
    tools=[read_file, edit_file, execute],   # 换成你的工具
    middleware=[ContextCompactionMiddleware()],
)

result = agent.invoke({"messages": [("human", "重构 auth 模块")]})
```

### 3. 自定义参数

```python
config = ContextCompactionConfig(
    tool_result_budget=8000,        # 单个工具结果上限
    snip_max_messages=60,           # 超过多少条消息开始裁中间
    microcompact_gap_minutes=30,    # 多久没用的工具结果算过期
    compact_threshold_fraction=0.85,  # 占用上下文窗口 85% 时触发摘要
    compact_keep_messages=20,       # 摘要后保留最近 20 条
    max_ptl_retries=3,              # prompt_too_long 最多重试几次
)

middleware = ContextCompactionMiddleware(
    config=config,
    summarizer=init_chat_model("openai:gpt-4o-mini"),  # 可选：用便宜模型做摘要
)
```

## 关键实现点

- **边界安全**：裁中间/丢头部时按「AI 工具调用 + 对应工具结果」分组，避免拆散
  一对 `tool_use` 和 `tool_result`，不会留下孤儿工具结果。
- **`prompt_too_long` 补救**：在 `wrap_model_call` 里捕获上下文超限异常，
  丢弃最旧消息后重试，并带熔断（最多重试 N 次）。
- **免费优先**：前三步不花钱，只有真的超过 token 预算才调用一次 LLM 摘要。
- **可换摘要模型**：`summarizer` 不传就用主模型，传了就用更便宜的模型做摘要。

## 注意

- token 估算用「中文 1 字 1 token、其余 4 字符 1 token」的粗略算法，够做阈值判断；
  生产环境可换成 `tiktoken` 或模型返回的真实用量。
- `micro_compact` 依赖工具结果的时间戳（`response_metadata["created_at"]` 等），
  没有时间戳的消息不会被清理。
