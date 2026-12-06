# -*- coding: utf-8 -*-

import re
import pymysql
from langgraph.graph import StateGraph, END
from langchain_ollama import ChatOllama
from typing import TypedDict, Optional

# ============ 1. 配置区 ============
MYSQL_CONFIG = {
    "host": "127.0.0.1",
    "port": 3306,
    "user": "root",
    "password": "root",   
    "database": "demo_nl2sql",
    "charset": "utf8mb4",
}

OLLAMA_MODEL = "qwen3.5:4b"   
MAX_RETRY = 2                  

# 只允许查询类语句，禁止写操作/删表等危险语句
FORBIDDEN = ["INSERT", "UPDATE", "DELETE", "DROP", "ALTER", "TRUNCATE",
             "CREATE", "GRANT", "REVOKE", "RENAME", "SET", "USE"]

# ============ 2. 初始化数据库和示例表 ============
def init_database():
    """先连上 MySQL（不指定库），建库和示例表，方便直接跑通演示。"""
    conn = pymysql.connect(host=MYSQL_CONFIG["host"], port=MYSQL_CONFIG["port"],
                           user=MYSQL_CONFIG["user"], password=MYSQL_CONFIG["password"],
                           charset=MYSQL_CONFIG["charset"])
    cur = conn.cursor()
    cur.execute(f"CREATE DATABASE IF NOT EXISTS {MYSQL_CONFIG['database']}")
    cur.execute(f"USE {MYSQL_CONFIG['database']}")

    cur.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INT PRIMARY KEY AUTO_INCREMENT,
            name VARCHAR(50),
            city VARCHAR(50),
            age INT
        )
    """)
    cur.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            id INT PRIMARY KEY AUTO_INCREMENT,
            user_id INT,
            amount DECIMAL(10,2),
            status VARCHAR(20),
            create_date DATE
        )
    """)

    # 示例数据（重复跑不会重复插入）
    cur.execute("SELECT COUNT(*) FROM users")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO users(name, city, age) VALUES (%s, %s, %s)",
            [("张三", "成都", 28), ("李四", "广州", 35), ("王五", "成都", 22),
             ("赵六", "上海", 30), ("钱七", "广州", 41)]
        )
    cur.execute("SELECT COUNT(*) FROM orders")
    if cur.fetchone()[0] == 0:
        cur.executemany(
            "INSERT INTO orders(user_id, amount, status, create_date) VALUES (%s,%s,%s,%s)",
            [(1, 199.00, "已完成", "2026-11-01"), (1, 350.50, "待付款", "2026-11-20"),
             (2, 89.90, "已完成", "2026-11-15"), (3, 520.00, "已完成", "2026-12-01"),
             (4, 120.00, "已取消", "2026-11-10"), (5, 660.00, "已完成", "2026-12-03")]
        )
    conn.commit()
    cur.close()
    conn.close()


def get_conn():
    return pymysql.connect(**MYSQL_CONFIG)


# ============ 3. 定义图的状态 ============
class AgentState(TypedDict):
    question: str            # 用户原始问题
    schema: str              # 检索到的表结构说明
    sql: str                 # 生成的 SQL
    error: Optional[str]    # 记录失败原因
    result: Optional[list]  # 查询结果
    answer: Optional[str]   # 最终自然语言回答
    retry: int               # 已重写次数


# ============ 4. 各个节点 ============
llm = ChatOllama(model=OLLAMA_MODEL, temperature=0)


def intent_check(state: AgentState) -> AgentState:
    """节点1：意图/权限校验。过滤空问题和明显的写操作意图。"""
    q = state["question"].strip()
    if not q:
        state["error"] = "问题为空"
        return state

    # 粗粒度：问题里直接出现删改库表意图的，直接拒绝
    bad_words = ["删除表", "修改表", "插入数据", "更新", "删除数据", "建表", "删库"]
    if any(w in q for w in bad_words):
        state["error"] = "仅支持查询，禁止写操作"
    return state


def schema_retrieve(state: AgentState) -> AgentState:
    """节点2：Schema 检索。从 information_schema 取出表名、字段名和注释。"""
    conn = get_conn()
    cur = conn.cursor()
    cur.execute("""
        SELECT TABLE_NAME, COLUMN_NAME, COLUMN_TYPE, COLUMN_COMMENT
        FROM information_schema.COLUMNS
        WHERE TABLE_SCHEMA = %s
        ORDER BY TABLE_NAME, ORDINAL_POSITION
    """, (MYSQL_CONFIG["database"],))
    rows = cur.fetchall()
    cur.close()
    conn.close()

    schema_lines = []
    for table, col, col_type, comment in rows:
        schema_lines.append(f"- {table}.{col} ({col_type}) {comment}".strip())
    state["schema"] = "\n".join(schema_lines)
    return state


def generate_sql(state: AgentState) -> AgentState:
    """节点3：SQL 生成。把表结构和问题交给本地大模型，返回一条 SELECT。"""
    prompt = f"""你是 MySQL 专家。根据下面的表结构，把用户问题翻译成一条可执行的 SELECT 查询。

表结构：
{state['schema']}

用户问题：{state['question']}

要求：只输出一条 SELECT 语句，不要解释，不要使用分号以外的符号。"""

    msg = llm.invoke(prompt)
    sql = extract_sql(msg.content)
    state["sql"] = sql
    state["error"] = None
    state["retry"] = state.get("retry", 0) + 1
    return state


def extract_sql(text: str) -> str:
    """从模型返回里提取 SQL：优先取 ```sql 代码块，否则取整段。"""
    m = re.search(r"```sql\s*(.*?)```", text, re.S | re.I)
    if m:
        return m.group(1).strip().rstrip(";")
    return text.strip().rstrip(";")


def validate_sql(state: AgentState) -> AgentState:
    """节点4：多层 SQL 校验。
    第1层：非空、只读；第2层：EXPLAIN 看能否生成执行计划。不通过就记 error 回退。"""
    sql = state["sql"]

    # 第1层：只读与危险关键字检查
    if not sql:
        state["error"] = "SQL 为空"
        return state
    upper = sql.upper()
    if not upper.startswith(("SELECT", "WITH")):
        state["error"] = "只允许 SELECT 查询"
        return state
    if any(f in upper for f in FORBIDDEN):
        state["error"] = "SQL 含禁止的写操作关键字"
        return state

    # 第2层：EXPLAIN 验证语法和执行计划（不真正取数）
    try:
        conn = get_conn()
        cur = conn.cursor()
        cur.execute("EXPLAIN " + sql)
        cur.fetchall()
        cur.close()
        conn.close()
    except Exception as e:
        state["error"] = f"EXPLAIN 校验失败: {e}"
    return state


def execute_sql(state: AgentState) -> AgentState:
    """节点5：EXPLAIN 已在上一步做过，这里真正执行查询并取回结果。"""
    try:
        conn = get_conn()
        cur = conn.cursor(pymysql.cursors.DictCursor)
        cur.execute(state["sql"])
        state["result"] = cur.fetchall()
        cur.close()
        conn.close()
        state["error"] = None
    except Exception as e:
        state["error"] = f"执行失败: {e}"
        state["result"] = None
    return state


def check_result(state: AgentState) -> AgentState:
    """节点6：结果校验。空结果或异常标记 error，交给路由决定是否回退重写。"""
    if state["error"]:
        return state
    if not state["result"]:
        state["error"] = "查询结果为空"
    return state


def answer(state: AgentState) -> AgentState:
    """节点7：把问题和结果交给大模型，生成自然语言回答。"""
    prompt = f"""根据查询结果回答用户问题。

用户问题：{state['question']}
SQL：{state['sql']}
查询结果：{state['result']}

用简洁的中文回答，结果为空就说明没有符合条件的数据。"""
    msg = llm.invoke(prompt)
    state["answer"] = msg.content
    return state


# ============ 5. 条件路由 ============
def route_after_validate(state: AgentState) -> str:
    """校验后：有错误且重试次数没用完 -> 回 SQL 生成；否则去执行。"""
    if state["error"] and state["retry"] <= MAX_RETRY:
        return "generate_sql"
    if state["error"]:
        return "end_fail"
    return "execute_sql"


def route_after_result(state: AgentState) -> str:
    """结果校验后：异常/空且可重试 -> 回 SQL 生成；否则出自然语言回答。"""
    if state["error"] and state["retry"] <= MAX_RETRY:
        return "generate_sql"
    if state["error"]:
        return "end_fail"
    return "answer"


def end_fail(state: AgentState) -> AgentState:
    """重试耗尽后的终止节点。"""
    state["answer"] = f"抱歉，多次尝试后仍无法完成查询。原因：{state['error']}"
    return state


# ============ 6. 组装 LangGraph ============
def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("intent_check", intent_check)
    graph.add_node("schema_retrieve", schema_retrieve)
    graph.add_node("generate_sql", generate_sql)
    graph.add_node("validate_sql", validate_sql)
    graph.add_node("execute_sql", execute_sql)
    graph.add_node("check_result", check_result)
    graph.add_node("answer", answer)
    graph.add_node("end_fail", end_fail)

    graph.set_entry_point("intent_check")
    graph.add_edge("intent_check", "schema_retrieve")
    graph.add_edge("schema_retrieve", "generate_sql")
    graph.add_edge("validate_sql", route_after_validate)
    graph.add_edge("execute_sql", "check_result")
    graph.add_edge("check_result", route_after_result)
    graph.add_edge("answer", END)
    graph.add_edge("end_fail", END)

    # 把 validate_sql 接到 generate_sql 之后
    graph.add_edge("generate_sql", "validate_sql")
    return graph.compile()


# ============ 7. 运行入口 ============
if __name__ == "__main__":
    init_database()
    app = build_graph()

    while True:
        question = input("\n请输入你的问题（输入 q 退出）：").strip()
        if question.lower() == "q":
            break

        final = app.invoke({
            "question": question,
            "schema": "", "sql": "", "error": None,
            "result": None, "answer": None, "retry": 0,
        })

        print("\n=== 生成的 SQL ===")
        print(final["sql"])
        print("\n=== 查询结果 ===")
        print(final["result"])
        print("\n=== 回答 ===")
        print(final["answer"])
