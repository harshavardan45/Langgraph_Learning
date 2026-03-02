from langgraph.graph import MessageGraph, END
from langchain_core.messages import HumanMessage
from chains import generation_chain, reflection_chain

# Node variable names for the graph
GENERATE = "generate"
REFLECT = "reflect"

# Create an instance of MessageGraph
graph = MessageGraph()

# state variable is used to hold the conversation messages basically it's a list of messages
def generate_tweet(state):
    return generation_chain.invoke({"messages": state})
#The "messages" variable is used to hold the conversation messages basically it's a list of messages

def reflect_tweet(messages):
    response = reflection_chain.invoke({"messages": messages})
    return [HumanMessage(content=response.content)]

# Define the condition for continuing the conversation
# If the length of the state is less than 6, continue reflecting; otherwise, end
def should_continue(state):
    if (len(state) < 6):
        return REFLECT
    return END

# Adding nodes to the graph
graph.add_node(GENERATE, generate_tweet)
graph.add_node(REFLECT, reflect_tweet)
# Set the entry point of the graph is mandatory
graph.set_entry_point(GENERATE)

# Adding conditional edges to the graph
graph.add_conditional_edges(GENERATE, should_continue, {
    REFLECT: REFLECT,
    END: END
})
# Adding edges to connect the nodes
graph.add_edge(REFLECT, GENERATE)

# Compile the graph to create an application
# This step is necessary to prepare the graph for invocation
app = graph.compile()

# Print the graph structure for debugging purposes
print("Graph structure:")
print(app.get_graph())
app.get_graph().print_ascii()


response = app.invoke([HumanMessage(content="Write a tweet about the SPA grand prix 2025")])
print(response)

# Basically State list has the values like [UserPrompt, Generation, Reflection, Generation, Reflection, Generation]
# The response will be a list of messages, where the last message is the AI's response