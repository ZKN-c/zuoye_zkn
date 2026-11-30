"""会话记忆存储：用 SQLite 落盘，服务重启后历史还在。

为什么不用内存 dict：
  uvicorn 多进程/多 worker 时，内存会各存各的；落盘才能部署后共享。
"""

import sqlite3
import threading
import time

_CREATE = """
CREATE TABLE IF NOT EXISTS messages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT    NOT NULL,
    role       TEXT    NOT NULL,   -- user / assistant
    content    TEXT    NOT NULL,
    created_at REAL    NOT NULL
);
"""


class ChatMemory:
    def __init__(self, db_path: str) -> None:
        self._lock = threading.Lock()
        # check_same_thread=False：允许在不同线程里用同一个连接（我们自己加锁）
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        with self._lock:
            self._conn.execute(_CREATE)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_msg_session ON messages(session_id, id)"
            )
            # WAL 让读写并发更顺，掉电也更安全
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.commit()

    def add(self, session_id: str, role: str, content: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO messages(session_id, role, content, created_at) VALUES (?,?,?,?)",
                (session_id, role, content, time.time()),
            )
            self._conn.commit()

    def recent(self, session_id: str, limit: int) -> list[dict]:
        """取最近 limit 条，返回顺序仍然是从旧到新。"""
        if limit <= 0:
            return []
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM messages WHERE session_id=? ORDER BY id DESC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [{"role": r, "content": c} for r, c in reversed(rows)]

    def all(self, session_id: str, limit: int = 200) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT role, content FROM messages WHERE session_id=? ORDER BY id ASC LIMIT ?",
                (session_id, limit),
            ).fetchall()
        return [{"role": r, "content": c} for r, c in rows]

    def clear(self, session_id: str) -> int:
        with self._lock:
            cur = self._conn.execute("DELETE FROM messages WHERE session_id=?", (session_id,))
            self._conn.commit()
        return cur.rowcount

    def sessions(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                """SELECT session_id, COUNT(*) AS msg_count, MAX(created_at) AS last_at
                   FROM messages GROUP BY session_id ORDER BY last_at DESC LIMIT 100"""
            ).fetchall()
        return [{"session_id": s, "msg_count": n, "last_at": t} for s, n, t in rows]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
