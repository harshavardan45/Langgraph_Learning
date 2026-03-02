from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END, add_messages
from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.graph import END, add_messages

import os
from dotenv import load_dotenv

load_dotenv()

llm = AzureChatOpenAI(
    api_key = os.getenv("AZURE_OPENAI_API_KEY"),
    model = os.getenv("AZURE_OPENAI_MODEL_NAME"),
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_version = os.getenv("AZURE_OPENAI_VERSION")
)

class HumanInLoopState(TypedDict):
    messages: Annotated[list, add_messages]

GENERATE_POST = "generate_post"
GET_REVIEW_DECISION = "get_review_decision"
POST = "post"
COLLECT_FEEDBACK = "collect_feedback"

def generate_post(state: HumanInLoopState): 
    return {
        "messages": [llm.invoke(state["messages"])]
    }

def get_review_decision(state: HumanInLoopState):  
    post_content = state["messages"][-1].content 
    
    print("\n📢 Current LinkedIn Post:\n")
    print(post_content)
    print("\n")

    decision = input("Post to LinkedIn? (yes/no): ")

    if decision.lower() == "yes":
        return "post"
    else:
        return "feedback"

def post(state):
    print("Posting to LinkedIn...")
    print("Post content:", state["messages"][-1].content)
    print("Post successful!")
    return {
        "messages": [AIMessage(content="Your post has been successfully published!")]
    }

def collect_feedback(state: HumanInLoopState):  
    feedback = input("How can I improve this post?")
    return {
        "messages": [HumanMessage(content=feedback)]
    }

graph = StateGraph(HumanInLoopState)

graph.add_node(GENERATE_POST, generate_post)
graph.add_node(GET_REVIEW_DECISION, get_review_decision)
graph.add_node(COLLECT_FEEDBACK, collect_feedback)
graph.add_node(POST, post)

graph.set_entry_point(GENERATE_POST)

graph.add_conditional_edges(GENERATE_POST, get_review_decision,{
    "post": POST,
    "feedback": COLLECT_FEEDBACK
})
graph.add_edge(POST, END)
graph.add_edge(COLLECT_FEEDBACK, GENERATE_POST)

app = graph.compile()

response = app.invoke({
    "messages": [HumanMessage(content="Write me a LinkedIn post on, i joined as a Graduate trainee engineer at siemens")]
})

print(response["messages"][-1].content)