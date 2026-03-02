## COMPLEX AND MANUAL STATE TRANSFORMATION

from langgraph.graph import StateGraph, END
from typing import TypedDict, List

class Incrementor(TypedDict):
    count : int
    sum : int
    history : dict[str, List]  # To keep track of the history of counts

def incrementor(state: Incrementor) -> Incrementor:
    """Increment the count by 1."""
    state["count"] += 1
    state["sum"] += state["count"]

    if "counts" not in state["history"] and "sum" not in state["history"]:
        state["history"]["counts"] = [state["count"]]
        state["history"]["sum"] = [state["sum"]]
    else:
        state["history"]["counts"].append(state["count"])
        state["history"]["sum"].append(state["sum"])

    return state

def should_continue(state):
    if state["count"] < 5:
        return "incrementor"
    return END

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
    "sum": 0,
    "history": {
        "counts": [],
        "sum": []
    }
}

response = app.invoke(state)
print(response)  # Should print 5, as the incrementor runs 5