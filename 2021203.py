### 子图

from langgraph.graph import StateGraph,START,END
from typing import TypedDict,Annotated
from operator import add
from langgraph.graph.message import add_messages,AnyMessage



# 子图的state
class SubState(TypedDict):
    foo: Annotated[list[int],add]

def node1(state: SubState) -> SubState:
    return {"foo": [state["foo"][-1] + 1]}

def node2(state: SubState) -> SubState:
    return {"foo": [state["foo"][-1] + 2]}


sub_graph = StateGraph(SubState)
sub_graph.add_node("node1", node1)
sub_graph.add_node("node2", node2)
sub_graph.add_edge(START, "node1")
sub_graph.add_edge("node1", "node2")
sub_graph.add_edge("node2", END)



sub_graph = sub_graph.compile()


#主图


class State(TypedDict):
    foo: Annotated[list[int],add]
    messages: Annotated[list[AnyMessage], add_messages]



def node_main1(state: State) -> State:
    return {"foo": [state["foo"][-1] + 5]}

def node_main2(state: State) -> State:
    return {"foo": [state["foo"][-1] + 6]}

def node_main3(state: State) -> State:
    return {"foo": [state["foo"][-1] + 7]}




main_graph = StateGraph(State)


main_graph.add_node("node_main1", node_main1)
main_graph.add_node("node_main2", node_main2)
main_graph.add_node("node_main3", node_main3)
main_graph.add_node("sub_graph", sub_graph)

main_graph.add_edge(START, "node_main1")
main_graph.add_edge("node_main1", "sub_graph")
main_graph.add_edge("node_main1", "node_main2")
main_graph.add_edge("node_main2", "node_main3")
main_graph.add_edge("sub_graph", "node_main3")
main_graph.add_edge("node_main3", END)


main_graph_compiled = main_graph.compile()


print(main_graph_compiled.invoke({"foo": [1], "messages": [("user","hello")]}))


    






