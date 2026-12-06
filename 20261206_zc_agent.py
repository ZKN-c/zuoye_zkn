"""
主从架构 LangGraph Demo（在你原代码基础上扩展，原有数值流水线全部保留）

新增的三件事：
1. 接入本地 Ollama 的 qwen3.5:4b 模型（langchain_ollama.ChatOllama）
2. 主从架构：主 Agent(MainGraph) 负责提问/调度/汇总/重写，子 Agent(SubGraph) 独立图负责干活
3. 两个 interrupt 向用户提问：
   - ask_task：开工前问你要做什么任务
   - review  ：出稿后问你满不满意，不满意就带着你的意见回到 rewrite 重写
"""

from typing import TypedDict, Annotated
from operator import add

from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.types import interrupt, Command
from langgraph.checkpoint.memory import InMemorySaver
from langchain_core.messages import AnyMessage, SystemMessage, HumanMessage
from langchain_ollama import ChatOllama

# ================= 0. 本地大模型 =================
MODEL_NAME = "qwen3.5:4b"
llm = ChatOllama(
    model=MODEL_NAME,
    base_url="http://localhost:11434",
    temperature=0.3,
)


def ask_llm(system: str, user: str) -> str:
    """统一入口：system 定角色，user 给内容，返回纯文本"""
    resp = llm.invoke([SystemMessage(content=system), HumanMessage(content=user)])
    return resp.content.strip()


# ================= 1. 子 Agent（独立的图） =================
class SubInput(TypedDict):
    task_num: int
    task: str
    messages: Annotated[list[AnyMessage], add_messages]


class SubOutput(TypedDict):
    sub_result: int
    sub_draft: str


def sub_agent_node(state: SubInput) -> SubOutput:
    """子 Agent：数值计算 + 调用 qwen3.5:4b 干活"""
    val = state["task_num"] + 1 + 2
    draft = ask_llm(
        system="你是执行型子 Agent，只负责产出初稿，不要寒暄、不要解释，直接输出正文。",
        user=f"请完成这个任务：{state.get('task', '')}",
    )
    return {"sub_result": val, "sub_draft": draft}


sub_graph = StateGraph(state_schema=SubInput, output_schema=SubOutput)
sub_graph.add_node("sub_agent", sub_agent_node)
sub_graph.add_edge(START, "sub_agent")
sub_graph.add_edge("sub_agent", END)
sub_graph = sub_graph.compile()


# ================= 2. 主 Agent 的 State =================
class MainState(TypedDict):
    foo: Annotated[list[int], add]
    messages: Annotated[list[AnyMessage], add_messages]
    task: str
    sub_agent_result: int | None
    draft: str
    feedback: str
    round: int


# ================= 3. 主 Agent 的节点 =================
def ask_task(state: MainState):
    """【向用户提问 1】开工前问任务，interrupt 暂停整个图"""
    answer = interrupt("请描述你想完成的任务（例如：写一段 100 字关于量子计算的科普）：")
    return {"task": answer.strip(), "messages": [HumanMessage(content=answer)]}


def main1(state: MainState):
    v = state["foo"][-1] + 5
    return {"foo": [v]}


def call_sub_agent(state: MainState):
    """【主 → 从】主 Agent 打包任务，调用子 Agent"""
    task = state["foo"][-1]
    sub_res = sub_graph.invoke({"task_num": task, "task": state["task"]})
    print(f"[主Agent] 已派发任务给子Agent，子Agent数值结果 = {sub_res['sub_result']}")
    return {
        "sub_agent_result": sub_res["sub_result"],
        "draft": sub_res["sub_draft"],
        "round": 0,
        "feedback": "",
    }


def main2(state: MainState):
    v = state["sub_agent_result"] + 6
    return {"foo": [v]}


def rewrite(state: MainState):
    """【重写】照任务和你的反馈重写"""
    r = state.get("round", 0) + 1
    feedback = state.get("feedback", "")
    print(f"[重写] 第 {r} 轮……")
    draft = ask_llm(
        system="你是文字重写专家。根据任务和用户反馈重写内容，只输出正文，不要任何解释。",
        user=(
            f"任务：{state['task']}\n\n"
            f"当前稿：{state['draft']}\n\n"
            f"用户修改意见：{feedback if feedback else '无，请润色提升表达质量'}"
        ),
    )
    return {"draft": draft, "round": r, "feedback": ""}


def review(state: MainState):
    """【向用户提问 2】出稿后问满意度"""
    ans = interrupt(
        f"\n===== 第 {state['round']} 版结果 =====\n{state['draft']}\n"
        f"================================\n"
        f"满意请输入 ok，否则直接输入修改意见："
    )
    ans = ans.strip()
    return {"feedback": "" if ans.lower() in ("ok", "o", "好", "满意", "可以") else ans}


def main3(state: MainState):
    v = state["foo"][-1] + 7
    return {"foo": [v]}


# ================= 4. 条件边 =================
MAX_ROUND = 3


def route_review(state: MainState) -> str:
    if state.get("feedback"):
        if state.get("round", 0) >= MAX_ROUND:
            print(f"[提示] 已达最大重写轮次 {MAX_ROUND}，直接收尾")
            return "main3"
        return "rewrite"
    return "main3"


# ================= 5. 组装主图 =================
main_graph = StateGraph(MainState)
main_graph.add_node("ask_task", ask_task)
main_graph.add_node("main1", main1)
main_graph.add_node("call_sub", call_sub_agent)
main_graph.add_node("main2", main2)
main_graph.add_node("rewrite", rewrite)
main_graph.add_node("review", review)
main_graph.add_node("main3", main3)

main_graph.add_edge(START, "ask_task")
main_graph.add_edge("ask_task", "main1")
main_graph.add_edge("main1", "call_sub")
main_graph.add_edge("call_sub", "main2")
main_graph.add_edge("main2", "rewrite")
main_graph.add_edge("rewrite", "review")
main_graph.add_conditional_edges("review", route_review, {"rewrite": "rewrite", "main3": "main3"})
main_graph.add_edge("main3", END)

g = main_graph.compile(checkpointer=InMemorySaver())


# ================= 6. 交互驱动 =================
def run_interactive():
    config = {"configurable": {"thread_id": "demo-001"}}
    state = g.invoke({"foo": [1], "messages": [("user", "hi")]}, config)

    while True:
        interrupts = state.get("__interrupt__")
        if not interrupts:
            break
        question = interrupts[0].value
        answer = input(f"{question}\n> ")
        state = g.invoke(Command(resume=answer), config)

    print("\n===== 最终 State =====")
    print("foo        :", state["foo"])
    print("子Agent结果 :", state["sub_agent_result"])
    print("重写轮次    :", state["round"])
    print("最终稿件    :")
    print(state["draft"])


if __name__ == "__main__":
    run_interactive()
#（注：内容由AI生成）