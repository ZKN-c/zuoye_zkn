# -*- coding: utf-8 -*-
"""test5.py —— 用 test3 的 tool loop 重写 test5，并加上记忆

【0】怎么改的（对照原 test5，不改思想只换节点）
    原 test5：StateGraph 只有一个 node1 自循环
              START -> node1 -> 条件边(看 foo[-1] > 10) -> node1 / END
              目的是演示“条件边成环”。
    新 test5：还是 StateGraph + 条件边，但节点换成 agent / tools 两个：
              START -> agent -> 条件边(模型有 tool_calls?) -> tools / END
                        tools -> agent                     ← 这条回边就是 tool loop
    记忆：手写 history 列表（和 test3 同一套思路）——不挂 checkpointer，
          图只管“一轮之内”的 tool loop，跨轮历史由外层 while 循环自己 append / 写回。
    原 demo 没有删，收进 demo_graph()，用 `python test5.py --demo` 还能跑。
"""

import os
import sys
from typing import Annotated, TypedDict

from langchain.messages import (
    AnyMessage,      # 消息联合类型，State 里存的就是它
    HumanMessage,    # 把用户在命令行敲的字包成一条用户消息
    SystemMessage,   # 每轮临时拼在消息列表最前面的角色设定
    ToolMessage,     # 工具结果，必须带 tool_call_id 才能对上那次调用
)
from langchain.tools import tool
from langchain_ollama import ChatOllama
# 注意：InMemorySaver 只给最后的 demo_graph() 用，主流程（chat）不挂 checkpointer
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages         # 记忆的关键：消息累加器
from pydantic import BaseModel, Field

from bash_tool import (
    evaluate_from_args,
    execute_from_args,
    run_bash_command,
    set_allowed_root,
)


# ---------------------------------------------------------------- 【2】模型与路径
# 和 test3 一模一样：本地 ollama 的 qwen3.5:4b
model = ChatOllama(model="qwen3.5:4b", base_url="http://127.0.0.1:11434")

# bash 工具只允许在“当前工作目录”里活动，超出范围会被它自己拦下来
set_allowed_root(os.getcwd())


# ---------------------------------------------------------------- 【3】工具（沿用 test3）
class GetWeatherInput(BaseModel):
    city: str = Field(description="城市名称")


class AddInput(BaseModel):
    a: int = Field(description="第一个数")
    b: int = Field(description="第二个数")


@tool(args_schema=GetWeatherInput)
def get_weather(city) -> str:
    """获取城市天气"""
    return f"The weather in {city} is sunny."


@tool(args_schema=AddInput)
def add(a, b) -> int:
    """相加"""
    return a + b


# ---------------------------------------------------------------- 【4】工具分发（沿用 test3）
def run_tool(tool_name: str, parameters: dict) -> str:
    """按工具名分发。test3 在 while 循环里直接调它，这里搬到 tools 节点里调。"""
    if tool_name == "get_weather":
        result = get_weather.invoke(parameters)
        # 原写法是 f"The weather in {city} is {result}"，会和 get_weather 自己的返回值
        # 重复一遍（"…is The weather in X is sunny."），这里直接返回结果。
        return str(result)
    if tool_name == "add":
        result = add.invoke(parameters)
        return f"The result of adding {parameters['a']} and {parameters['b']} is {result}"
    if tool_name == "run_bash_command":
        evaluation = evaluate_from_args(parameters)   # 第一层：参数校验 + 命令策略
        if evaluation.action == "ask":                # 需要用户点头的写/网络命令
            print("需要确认后才会执行")
            print(f"命令: {evaluation.command}")
            print(f"原因: {evaluation.reason}")
            answer = input("允许执行? [y/N] ").strip().lower()
            if answer == "y":
                result = execute_from_args(parameters, user_approved=True)
            else:
                result = "Error: 用户拒绝执行该命令。"
        else:                                         # allow 直接跑；deny/error 由 execute 自己返回原因
            result = execute_from_args(parameters, user_approved=False)
        return f"The result of running the command {parameters.get('command', '')} is {result}"
    return "工具不存在"


# 把三个工具交给模型，模型才会产出 tool_calls；run_bash_command 是 bash_tool.py 里的 @tool
model_with_tools = model.bind_tools([get_weather, add, run_bash_command])

SYSTEM_PROMPT = (
    f"你是一个 coding agent，当前工作目录是 {os.getcwd()}。"
    "需要查看或修改文件时，调用 run_bash_command。"
    "只读命令会直接执行。写入、删除和网络命令必须等用户确认后才会执行。"
    "sudo、shutdown、reboot、删除根目录、命令替换，以及写入 /dev、/proc、/sys 会被直接拒绝。"
    "你可以看到之前所有轮次的对话，回答时可以直接引用它们。"
)


# ---------------------------------------------------------------- 【5】State（关键改动）
class AgentState(TypedDict):
    # 原 test5 的 State 是 foo / a / b 这种业务字段；
    # 现在改成只存 messages，用 add_messages 做“累加”：
    #   节点里 return {"messages": [新消息]}，框架会 append 而不是覆盖。
    # 注意：add_messages 只在“一次 invoke 之内”累加，跨轮记忆不靠它，靠外层手写的 history。
    messages: Annotated[list[AnyMessage], add_messages]


# ---------------------------------------------------------------- 【6】agent 节点
def agent_node(state: AgentState) -> dict:
    """原 node1 的位置换成“问模型”。有 tool_calls 就交给条件边去走 tools。"""
    # 系统提示每轮临时拼，不进 State，避免历史里堆一堆重复的 system
    messages = [SystemMessage(content=SYSTEM_PROMPT)] + state["messages"]
    res = model_with_tools.invoke(messages)
    return {"messages": [res]}   # add_messages 自动 append


# ---------------------------------------------------------------- 【7】tools 节点
def tools_node(state: AgentState) -> dict:
    """test3 while 循环里那段 `for tools in res.tool_calls` 搬到这里。"""
    last = state["messages"][-1]
    outputs: list[ToolMessage] = []
    for call in last.tool_calls:
        print(f"[工具调用] {call['name']}({call['args']})")
        result = run_tool(call["name"], call["args"])
        # tool_call_id 必须和模型发起的调用对上，否则下一轮模型会报“找不到工具结果”
        outputs.append(
            ToolMessage(content=str(result), tool_call_id=call["id"], name=call["name"])
        )
    return {"messages": outputs}


# ---------------------------------------------------------------- 【8】条件边（沿用 test5 的写法）
def route(state: AgentState) -> str:
    """原 cond_edge 是判断 foo[-1] > 10；这里判断“最后一条 AI 消息有没有要求调工具”。"""
    last = state["messages"][-1]
    if getattr(last, "tool_calls", None):
        return "tools"    # 有工具要调 -> 去 tools 节点
    return END           # 没有 -> 模型已经给出最终回答，结束


# ---------------------------------------------------------------- 【9】建图
builder = StateGraph(AgentState)

builder.add_node("agent", agent_node)
builder.add_node("tools", tools_node)

builder.add_edge(START, "agent")                                   # 入口固定进 agent
builder.add_conditional_edges(                                     # agent 之后分两路
    "agent",
    route,
    {"tools": "tools", END: END},
)
builder.add_edge("tools", "agent")                                 # ★ 回边：tools 回到 agent，成环

# ---------------------------------------------------------------- 【10】手写 history + 交互主循环
# 不挂 checkpointer，就是 test3 的思路：记忆 = 一个普通 list，谁用谁维护。
# compile() 不带 checkpointer，图里就不会有跨轮状态，get_state / thread_id 也都用不上。
compiled_graph = builder.compile()

# 手写的记忆就是这一个 list，和 test3 的 history 完全同一个东西
history: list[AnyMessage] = []


def chat() -> None:
    global history                      # 下面要给 history 整体重新赋值，所以得声明 global
    history = []                        # 手写记忆：只在内存里，程序退出即丢
    config = {"recursion_limit": 25}    # 防止模型无限自问自答（每次经过节点算一步）

    print("输入 exit 退出；清空历史输入 /new")
    while True:
        user_input = input("你: ").strip()
        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit", "q"}:
            break
        if user_input == "/new":
            history = []                # 手写记忆的好处：想清就清，一行搞定
            print("[记忆] 历史已清空")
            continue

        # 1. 这一轮的用户消息先 append 进 history（等价 test3 的 history.append({"role": "user", ...})）
        history.append(HumanMessage(content=user_input))

        # 2. 整段 history 塞进 State 交给图；图内部的 add_messages 会在后面接着追加
        #    AI(tool_calls) -> ToolMessage -> AI，这一段的循环由图自己跑完
        result = compiled_graph.invoke({"messages": history}, config=config)

        # 3. 图跑完后把整段消息写回 history
        #    （等价 test3 里逐条 history.append(ToolMessage(...)) / history.append({"role": "assistant", ...})）
        history = result["messages"]

        answer = result["messages"][-1].content
        print(f"助手: {answer}")
        print(f"[记忆] 当前 history 累计 {len(history)} 条消息\n")


# ---------------------------------------------------------------- 【11】原 test5 的 demo 原样保留
def demo_graph() -> None:
    """原 test5：单节点自循环 + 条件边，用来验证“成环和退出条件”是否正常。"""

    class State(TypedDict):
        foo: list[int]
        a: int
        b: int

    def node1(state: State) -> State:
        foo_int = state["a"] + state["b"]
        return {"foo": state["foo"] + [foo_int], "a": state["a"] + 1, "b": state["b"] + 1}

    # 条件边函数
    def cond_edge(state: State) -> str:
        if state["foo"][-1] > 10:
            return END
        return "node1"

    graph = StateGraph(State)
    graph.add_node("node1", node1)
    graph.add_edge(START, "node1")
    graph.add_conditional_edges("node1", cond_edge, ["node1", END])

    checkpoint = InMemorySaver()
    compiled = graph.compile(checkpointer=checkpoint)

    # 原代码直接 invoke(...) 会报错：挂了 checkpointer 后必须给 thread_id，
    # 否则框架不知道这份 state 存哪（ValueError: Checkpointer requires ... 'thread_id'）。
    # 两次用不同 thread_id，避免第二次从第一次的 state 上接着跑。
    res = compiled.invoke({"a": 1, "b": 2, "foo": []}, {"configurable": {"thread_id": "demo-1"}})
    print(res)

    res2 = compiled.invoke({"a": 10, "b": 10, "foo": []}, {"configurable": {"thread_id": "demo-2"}})
    print(res2)


if __name__ == "__main__":
    if "--demo" in sys.argv:
        demo_graph()
    else:
        chat()
