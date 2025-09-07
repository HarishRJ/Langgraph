from typing import List,TypedDict
from pydantic import BaseModel
from langchain_core.messages import BaseMessage, ToolMessage, HumanMessage, AIMessage
from langgraph.graph import END, StateGraph

# Import your chains and tool executor
from chains import first_responder_chain, revisor_chain
from execute_tools import execute_tools

# Define the agent state
class AgentState(TypedDict):
    messages: List[BaseMessage]

# Create the graph
graph = StateGraph(AgentState)
MAX_ITERATIONS = 2


def first_responder_node(state):
    ai_message = first_responder_chain.invoke({"messages": state["messages"]})
    return {"messages": state["messages"] + [ai_message]}

def revisor_node(state):
    ai_message = revisor_chain.invoke({"messages": state["messages"]})
    return {"messages": state["messages"] + [ai_message]}



# Add nodes
graph.add_node("draft", first_responder_node)
graph.add_node("execute_tools", execute_tools)
graph.add_node("revisor", revisor_node)

# Add edges
graph.add_edge("draft", "execute_tools")
graph.add_edge("execute_tools", "revisor")

# Define reflexion loop logic
def event_loop(state: dict) -> str:
    messages = state["messages"]
    count_tool_visits = sum(isinstance(msg, ToolMessage) for msg in messages)
    if count_tool_visits > MAX_ITERATIONS:
        return END
    return "execute_tools"

graph.add_conditional_edges("revisor", event_loop)
graph.set_entry_point("draft")

# Compile the graph
app = graph.compile()

# Visualize the graph (optional)
print(app.get_graph().draw_mermaid())

# Invoke the graph with a valid initial state
response = app.invoke({
    "messages": [HumanMessage(content="Write about how small business can leverage AI to grow")]
})

# Safely extract and print the final answer
final_message = response["messages"][-1]

if isinstance(final_message, AIMessage) and final_message.tool_calls:
    print("Final Answer:", final_message.tool_calls[0]["args"]["answer"])
else:
    print("No tool call found in final message.")

# Optional: print full message history
for msg in response["messages"]:
    print(msg)
