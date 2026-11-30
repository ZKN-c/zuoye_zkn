"""对外接口的请求/响应结构（Pydantic 会自动做校验 + 生成文档）。"""

from typing import Literal

from pydantic import BaseModel, Field

Role = Literal["system", "user", "assistant"]


# ---------------- 自有接口 ----------------
class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, description="用户这一轮输入的内容")
    session_id: str = Field("default", description="会话 ID；同一个 ID 共享上下文记忆")
    system_prompt: str | None = Field(None, description="临时覆盖默认人设，不传则用配置")
    temperature: float | None = Field(None, ge=0, le=2, description="临时覆盖温度")
    stream: bool = Field(False, description="是否流式返回（建议用 /chat/stream 接口）")


class ChatResponse(BaseModel):
    reply: str
    session_id: str
    model: str
    usage: dict | None = None


class MessageOut(BaseModel):
    role: str
    content: str


class HistoryResponse(BaseModel):
    session_id: str
    messages: list[MessageOut]


# ---------------- OpenAI 兼容接口 ----------------
class OAMessage(BaseModel):
    role: Role
    content: str


class OAChatRequest(BaseModel):
    model: str | None = None
    messages: list[OAMessage]
    stream: bool = False
    temperature: float | None = Field(None, ge=0, le=2)
    user: str | None = None
