from langgraph.graph import MessageGraph, END
from langchain_core.messages import BaseMessage, ToolMessage
from typing import List
from chains import first_responder_chain, revisor_chain
from execute_tools import execute_tools
import json

graph = MessageGraph()
MAX_ITERATIONS = 2  # Maximum number of iterations for the revisor

# Define the nodes in the graph
graph.add_node("RESPONDER", first_responder_chain)
graph.add_node("execute_tools", execute_tools)
# The execute_tools node processes the tool calls from the AI message and executes search queries.
graph.add_node("REVISOR", revisor_chain)

graph.set_entry_point("RESPONDER")

def event_loop(state: List[BaseMessage]) -> str:
    count_tool_visits = sum(isinstance(item, ToolMessage) for item in state)
    num_iterations = count_tool_visits
    if num_iterations > MAX_ITERATIONS:
        return END
    return "execute_tools"


graph.add_edge("RESPONDER", "execute_tools")
graph.add_edge("execute_tools", "REVISOR")
graph.add_conditional_edges("REVISOR", event_loop, {
    "execute_tools": "execute_tools",
    END: END
})

app = graph.compile()

print("Graph structure:")
print(app.get_graph().draw_mermaid())

response = app.invoke("What is the impact of AI on society?")
print(response[-1].tool_calls[0]["args"]["answer"])