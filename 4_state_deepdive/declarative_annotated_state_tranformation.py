## DECLARATIVE ANNOTATED STATE TRANSFORMATION

from langgraph.graph import StateGraph, END
from typing import TypedDict, List, Annotated
import operator

class History(TypedDict):
    counts: Annotated[List[int], operator.concat]
    sum: Annotated[List[int], operator.concat]

class Incrementor(TypedDict):
    count: int
# This Annotated thing is gonna keep track of the previous value of sum and then any
# time there's a new sum that is returned, it will add the previous sum to the current count
    sum: Annotated[int, operator.add]  # Using operator.add to define the sum operation
    history: History  # Use the custom History TypedDict

def incrementor(state: Incrementor) -> Incrementor:
    """Increment the count by 1."""
    state["count"] += 1
    state["sum"] = state["count"]

    state["history"]["counts"].append(state["count"])
    # Use previous sum if available, else start from 0
    prev_sum = state["history"]["sum"][-1] if state["history"]["sum"] else 0
    state["history"]["sum"].append(state["sum"]+prev_sum)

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