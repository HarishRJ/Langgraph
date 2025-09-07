from typing import Dict,TypedDict,List
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage,BaseMessage
from langgraph.graph import END, StateGraph
from chains import generation_chain, reflection_chain

load_dotenv()

# Node names
REFLECT = "reflect"
GENERATE = "generate"

class AgentState(TypedDict):
    messages: List[BaseMessage]

graph = StateGraph(AgentState)


# Generation node: takes state dict with "messages" key
def generate_node(state: Dict):
    response = generation_chain.invoke({"messages": state["messages"]})
    # Append the new message to the state
    updated_messages = state["messages"] + [response]
    return {"messages": updated_messages}

# Reflection node: takes state dict with "messages" key
def reflect_node(state: Dict):
    response = reflection_chain.invoke({"messages": state["messages"]})
    # Add the reflection as a HumanMessage
    updated_messages = state["messages"] + [HumanMessage(content=response.content)]
    return {"messages": updated_messages}

# Add nodes
graph.add_node(GENERATE, generate_node)
graph.add_node(REFLECT, reflect_node)

# Set entry point
graph.set_entry_point(GENERATE)

# Conditional logic to decide when to end
def should_continue(state: Dict):
    if len(state["messages"]) > 3:
        return END
    return REFLECT

# Add conditional edges
graph.add_conditional_edges(GENERATE, should_continue)
graph.add_edge(REFLECT, GENERATE)

# Compile the graph
app = graph.compile()

# Visualize the graph
print(app.get_graph().draw_mermaid())
app.get_graph().print_ascii()

# # Run the graph with initial state
initial_state = {"messages": [HumanMessage(content="AI Agents taking over content creation")]}
response = app.invoke(initial_state)

# Print final state
print(response)