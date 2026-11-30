"""FastAPI 入口。

对外提供三类能力：
  1. 自有 REST 接口   POST /chat、POST /chat/stream、会话管理接口
  2. OpenAI 兼容接口  POST /v1/chat/completions（任何 OpenAI SDK / 第三方客户端可直接接入）
  3. 自带网页          GET /  （浏览器里点开就能聊，用来验证服务是否正常）

启动：uvicorn app.main:app --host 0.0.0.0 --port 8000
文档：http://127.0.0.1:8000/docs
"""

import json
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from .config import settings
from .llm import build_messages, chat_once, chat_stream
from .memory import ChatMemory
from .schemas import (
    ChatRequest,
    ChatResponse,
    HistoryResponse,
    MessageOut,
    OAChatRequest,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("chat_api")

BASE_DIR = Path(__file__).resolve().parent.parent
memory: ChatMemory = None  # 启动时创建，见 lifespan


@asynccontextmanager
async def lifespan(app: FastAPI):
    global memory
    memory = ChatMemory(settings.db_path)
    if not settings.api_key:
        logger.warning("未配置 OPENAI_API_KEY，调用模型会失败！请在 .env 里补上。")
    logger.info("模型=%s base_url=%s 历史窗口=%s",
                settings.model_name, settings.base_url, settings.max_history)
    yield
    memory.close()


app = FastAPI(
    title="LangChain 对话服务",
    description="基于 LangChain + FastAPI 封装的对话接口，支持多轮记忆与流式输出。",
    version="1.0.0",
    lifespan=lifespan,
)

# 允许跨域，方便前端/第三方页面直接调用（生产环境可收窄成具体域名）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

api = APIRouter()


# ---------------- 鉴权（API_TOKEN 为空则跳过） ----------------
async def auth(authorization: str | None = Header(default=None)) -> None:
    if not settings.api_token:
        return
    token = (authorization or "")
    if token.lower().startswith("bearer "):
        token = token[7:]
    if token.strip() != settings.api_token:
        raise HTTPException(
            status_code=401,
            detail="无效或缺失的访问令牌",
            headers={"WWW-Authenticate": "Bearer"},
        )


def _sse(payload: dict | str) -> str:
    """把一条数据包成 SSE 格式（data: xxx\\n\\n）。"""
    body = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False)
    return f"data: {body}\n\n"


SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",  # 关键：告诉 Nginx 别缓冲，否则流式会一次性吐出来
}


# ================= 基础 =================
@api.get("/health", summary="健康检查")
async def health() -> dict:
    return {
        "status": "ok",
        "model": settings.model_name,
        "auth_required": bool(settings.api_token),
        "time": int(time.time()),
    }


# ================= 自有对话接口 =================
@api.post("/chat", response_model=ChatResponse, summary="对话（非流式）")
async def chat(req: ChatRequest, _: None = Depends(auth)):
    if req.stream:
        # 传了 stream=true 也允许，直接转成流式返回
        raise HTTPException(status_code=400, detail="请改用 POST /chat/stream 获取流式结果")

    history = memory.recent(req.session_id, settings.max_history)
    messages = build_messages(req.message, history, req.system_prompt)
    memory.add(req.session_id, "user", req.message)

    try:
        reply, usage = await chat_once(messages, req.temperature)
    except Exception as exc:  # 模型/网络错误统一转 502，避免服务崩掉
        logger.exception("模型调用失败")
        raise HTTPException(status_code=502, detail=f"模型调用失败：{exc}") from exc

    memory.add(req.session_id, "assistant", reply)
    return ChatResponse(
        reply=reply,
        session_id=req.session_id,
        model=settings.model_name,
        usage=usage,
    )


@api.post("/chat/stream", summary="对话（流式 SSE）")
async def chat_stream_api(req: ChatRequest, request: Request, _: None = Depends(auth)):
    history = memory.recent(req.session_id, settings.max_history)
    messages = build_messages(req.message, history, req.system_prompt)
    memory.add(req.session_id, "user", req.message)

    async def gen():
        collected: list[str] = []
        try:
            yield _sse({"session_id": req.session_id, "model": settings.model_name})
            async for delta in chat_stream(messages, req.temperature):
                collected.append(delta)
                yield _sse({"delta": delta})
                if await request.is_disconnected():  # 客户端断了就别再烧 token
                    logger.info("客户端已断开，停止生成")
                    return
        except Exception as exc:
            logger.exception("流式生成失败")
            yield _sse({"error": f"模型调用失败：{exc}"})
            return

        full = "".join(collected)
        memory.add(req.session_id, "assistant", full)
        yield _sse({"done": True, "reply": full})
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE_HEADERS)


# ================= 会话管理 =================
@api.get("/sessions", summary="列出会话")
async def list_sessions(_: None = Depends(auth)) -> list[dict]:
    return memory.sessions()


@api.get("/sessions/{session_id}/history", response_model=HistoryResponse, summary="查看历史")
async def get_history(session_id: str, _: None = Depends(auth)):
    return HistoryResponse(
        session_id=session_id,
        messages=[MessageOut(**m) for m in memory.all(session_id)],
    )


@api.delete("/sessions/{session_id}", summary="清空某个会话")
async def clear_session(session_id: str, _: None = Depends(auth)) -> dict:
    return {"session_id": session_id, "deleted": memory.clear(session_id)}


# ================= OpenAI 兼容接口 =================
_ROLE_MAP = {"system": SystemMessage, "user": HumanMessage, "assistant": AIMessage}


@api.get("/v1/models", summary="模型列表（OpenAI 兼容）")
async def list_models() -> dict:
    return {
        "object": "list",
        "data": [{"id": settings.model_name, "object": "model", "owned_by": "langchain-fastapi"}],
    }


@api.post("/v1/chat/completions", summary="对话（OpenAI 兼容，可直接被任意 OpenAI SDK 调用）")
async def oa_completions(req: OAChatRequest, _: None = Depends(auth)):
    msgs = [_ROLE_MAP[m.role](content=m.content) for m in req.messages]
    cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
    created = int(time.time())
    temperature = req.temperature if req.temperature is not None else settings.temperature
    model = settings.model_name

    if not req.stream:
        try:
            reply, usage = await chat_once(msgs, temperature)
        except Exception as exc:
            logger.exception("模型调用失败")
            raise HTTPException(status_code=502, detail=f"模型调用失败：{exc}") from exc
        return {
            "id": cid,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": reply},
                    "finish_reason": "stop",
                }
            ],
            "usage": usage or {},
        }

    async def gen():
        try:
            # 第一帧按 OpenAI 规范带 role
            yield _sse({
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                             "finish_reason": None}],
            })
            async for delta in chat_stream(msgs, temperature):
                yield _sse({
                    "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {"content": delta}, "finish_reason": None}],
                })
            yield _sse({
                "id": cid, "object": "chat.completion.chunk", "created": created, "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            })
            yield "data: [DONE]\n\n"
        except Exception as exc:
            logger.exception("流式生成失败")
            yield _sse({"error": {"message": f"模型调用失败：{exc}", "type": "upstream_error"}})

    return StreamingResponse(gen(), media_type="text/event-stream", headers=SSE_HEADERS)


app.include_router(api)

# 自带调试网页
app.mount("/static", StaticFiles(directory=str(BASE_DIR / "static")), name="static")


@app.get("/", include_in_schema=False)
async def index():
    return FileResponse(str(BASE_DIR / "static" / "index.html"))
