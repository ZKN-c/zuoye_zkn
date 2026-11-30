"""配置集中管理：所有可变参数都从 .env / 环境变量读取，代码里不写死任何密钥。"""

import os

from dotenv import load_dotenv

load_dotenv()  # 读取项目根目录下的 .env


def _get(name: str, default: str = "") -> str:
    """取字符串配置，去掉首尾空格/引号（防止 .env 里多敲了空格）。"""
    return os.getenv(name, default).strip().strip('"').strip("'")


class Settings:
    # ---------- 模型 ----------
    api_key: str = _get("OPENAI_API_KEY")
    base_url: str = _get(
        "OPENAI_BASE_URL",
        "https://cn-beijing.maas.qianwenaiapi.com/compatible-mode/v1",
    )
    model_name: str = _get("MODEL_NAME", "qwen4-max")
    temperature: float = float(_get("TEMPERATURE", "0.7"))
    top_p: float = float(_get("TOP_P", "0.9"))
    # 0 表示不限制（交给服务端默认）
    max_tokens: int | None = int(_get("MAX_TOKENS", "0")) or None
    timeout: float = float(_get("TIMEOUT", "120"))

    # ---------- 对话 ----------
    system_prompt: str = _get(
        "SYSTEM_PROMPT",
        "你是一个乐于助人的中文 AI 助手，回答简洁准确。",
    )
    # 每次请求最多带多少条历史消息进上下文（防止 token 爆炸）
    max_history: int = int(_get("MAX_HISTORY", "20"))

    # ---------- 存储与安全 ----------
    db_path: str = _get("DB_PATH", "chat.db")
    # 为空表示不鉴权；部署到公网时务必设置
    api_token: str = _get("API_TOKEN")

    # ---------- 服务 ----------
    host: str = _get("HOST", "0.0.0.0")
    port: int = int(_get("PORT", "8000"))


settings = Settings()
