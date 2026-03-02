import os
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()

from langchain_core.messages import HumanMessage, AIMessage
from langchain_openai import AzureChatOpenAI
from dotenv import load_dotenv
from langgraph.prebuilt import ToolNode
from typing import Annotated, TypedDict
from langgraph.graph import StateGraph, END, add_messages
from langchain_tavily import TavilySearch

# Load environment variables from .env file
load_dotenv()

class ChildState(TypedDict):
    messages : Annotated[list, add_messages]

llm = AzureChatOpenAI(
    api_key = os.getenv("AZURE_OPENAI_API_KEY"),
    model = os.getenv("AZURE_OPENAI_MODEL_NAME"),
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_version = os.getenv("AZURE_OPENAI_VERSION")
)

tavily = TavilySearch(
    api_key = os.getenv("TAVILY_API_KEY"),
    max_results = 3,
)

tools = [tavily]

llm_with_tools = llm.bind_tools(tools = tools)

def agent(state):
    return {
        "messages": [llm_with_tools.invoke(state["messages"])]
    }

def router(state: ChildState):
    last_message = state["messages"][-1]
    if (hasattr(last_message, "tool_calls") and len(last_message.tool_calls)>0):
        print("Routing to tool")
        return "tool_node"
    else:
        return "end"

tool_node = ToolNode(tools = tools)

subgraph = StateGraph(ChildState)

subgraph.add_node("agent", agent)
subgraph.add_node("tool_node", tool_node)

subgraph.set_entry_point("agent")

subgraph.add_conditional_edges("agent", router, {
    "tool_node": "tool_node",
    "end": END
})
subgraph.add_edge("tool_node", "agent")

search_app = subgraph.compile()

# search_app.invoke({"messages": [HumanMessage(content="How is the weather in Markapur?")]})