from typing import TypedDict, List,Annotated
import operator
from langgraph.graph import StateGraph, END

class SimpleState(TypedDict):
    count: int
    sum: Annotated[int,operator.add]
    history: Annotated[List[int],operator.concat]

def increment_node(state: SimpleState) -> SimpleState:
    updated_count = state["count"] + 1
    return {
        "count": updated_count,
        "sum": updated_count,
        "history": [updated_count]
    }

def should_continue(state: SimpleState):
    if state["count"] > 5:
        return END   # ✅ Use constant, not string
    return "continue"

graph = StateGraph(SimpleState)

graph.add_node("increment", increment_node)

graph.add_conditional_edges(
    "increment",
    should_continue,
    {
        "continue": "increment",
        END: END  
    }
)

graph.set_entry_point("increment")

# Initial state
state = {
    "count": 0,
    "sum": 0,
    "history": []
}

app = graph.compile()

# print(app.get_graph().draw_mermaid())
# app.get_graph().print_ascii()

response = app.invoke(state)
print(response)