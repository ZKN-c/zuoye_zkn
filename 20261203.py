from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from operator import add
from langgraph.graph.message import add_messages,AnyMessage

# ========== 子Agent独立输入输出 ==========
class SubInput(TypedDict):
    task_num: int
class SubOutput(TypedDict):
    sub_result: int

def sub_agent_node(state: SubInput) -> SubOutput:
    # 模拟子Agent思考/调用LLM/工具
    val = state["task_num"] + 1 + 2
    return {"sub_result": val}

sub_graph = StateGraph(SubInput, output=SubOutput)
sub_graph.add_node("sub_agent", sub_agent_node)
sub_graph.add_edge(START, "sub_agent")
sub_graph.add_edge("sub_agent", END)
sub_graph = sub_graph.compile()

# ========== 主Agent State ==========
class MainState(TypedDict):
    foo: Annotated[list[int], add]
    messages: Annotated[list[AnyMessage], add_messages]
    sub_agent_result: int | None

def main1(state: MainState):
    v = state["foo"][-1] + 5
    return {"foo": [v]}

def call_sub_agent(state: MainState):
    # 主Agent打包任务，调用子Agent
    task = state["foo"][-1]
    sub_res = sub_graph.invoke({"task_num": task})
    return {"sub_agent_result": sub_res["sub_result"]}

def main2(state: MainState):
    v = state["sub_agent_result"] + 6
    return {"foo": [v]}

def main3(state: MainState):
    v = state["foo"][-1] + 7
    return {"foo": [v]}

main_graph = StateGraph(MainState)
main_graph.add_node("main1", main1)
main_graph.add_node("call_sub", call_sub_agent)
main_graph.add_node("main2", main2)
main_graph.add_node("main3", main3)

main_graph.add_edge(START, "main1")
main_graph.add_edge("main1", "call_sub")
main_graph.add_edge("call_sub", "main2")
main_graph.add_edge("main2", "main3")
main_graph.add_edge("main3", END)

g = main_graph.compile()
print(g.invoke({"foo":[1], "messages":[("user","hi")]}))






