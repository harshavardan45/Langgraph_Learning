## BASIC STATE GRAPH

from langgraph.graph import StateGraph, END
from typing import TypedDict

class Incrementor(TypedDict):
    count : int

def incrementor(state: Incrementor) -> Incrementor:
    """Increment the count by 1."""
    state["count"] += 1
    return state

def should_continue(state):
    if state["count"] < 5:
        return "incrementor"
    return END

# The state_schema parameter in StateGraph defines the structure and type of the state that 
# will be passed between nodes in the graph. It ensures that every node receives and returns 
# data in a consistent format, enabling type checking and validation throughout the workflow.
graph = StateGraph(state_schema=Incrementor)

graph.add_node("incrementor", incrementor)
graph.set_entry_point("incrementor")

graph.add_conditional_edges("incrementor", should_continue, {
    "incrementor": "incrementor",
    END: END
})

app = graph.compile()

print("Graph structure:")
print(app.get_graph().draw_mermaid())

state = {
    "count": 0,
}

response = app.invoke(state)
print(response)  # Should print 5, as the incrementor runs 5