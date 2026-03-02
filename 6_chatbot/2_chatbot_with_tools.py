import os
import certifi
os.environ["SSL_CERT_FILE"] = certifi.where()
# This code sets the SSL_CERT_FILE environment variable to use certifi's up-to-date CA 
# certificates, ensuring Python uses trusted certificates for secure HTTPS connections and 
# helping to prevent SSL errors when calling APIs.

# SSL (Secure Sockets Layer) is a security protocol that encrypts data sent between your 
# computer and a server over the internet, protecting it from eavesdropping or tampering. 
# Modern systems use TLS (Transport Layer Security), but "SSL" is still commonly used to refer to both.

# CA (Certificate Authority) is a trusted organization that issues digital certificates. 
# These certificates verify the identity of websites and servers, ensuring that when you 
# connect to a site (like an API), you are really talking to the legitimate server and not an imposter.

# In summary:

# SSL secures your internet connection.
# CA is a trusted third party that vouches for the identity of servers using digital certificates.

from typing import TypedDict, Annotated
from langgraph.graph import add_messages, StateGraph, END
from langchain_openai import AzureChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage
from langchain.agents import tool
from datetime import datetime
from dotenv import load_dotenv
# from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode

load_dotenv()

class BasicChatBot(TypedDict):
    messages: Annotated[list, add_messages]

search_tool = TavilySearch(
    api_key=os.getenv("TAVILY_API_KEY"),
    max_results=3)

@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """ Returns the current date and time in the specified format """

    current_time = datetime.now()
    formatted_time = current_time.strftime(format)
    return formatted_time

tools = [search_tool]

llm = AzureChatOpenAI(
    api_key = os.getenv("AZURE_OPENAI_API_KEY"),
    model = os.getenv("AZURE_OPENAI_MODEL_NAME"),
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_version = os.getenv("AZURE_OPENAI_VERSION")
)

llm_with_tools = llm.bind_tools(tools=tools)

def chatbot(state: BasicChatBot):
    return {
        "messages": [llm_with_tools.invoke(state["messages"])], 
    }

def tools_router(state: BasicChatBot):
    last_message = state["messages"][-1]

    if(hasattr(last_message, "tool_calls") and len(last_message.tool_calls) > 0):
        return "tool_node"
    else: 
        return END
    
# ToolNode class takes a list of tools and handles tool calls then it executes that particular tool
# and it automatically creates a tool message and appends it to the messages list
tool_node = ToolNode(tools=tools)

graph = StateGraph(BasicChatBot)

graph.add_node("chatbot", chatbot)
graph.add_node("tool_node", tool_node)
graph.set_entry_point("chatbot")

graph.add_conditional_edges("chatbot", tools_router, {
    "tool_node": "tool_node",
    END: END
})

graph.add_edge("tool_node", "chatbot")

app = graph.compile()

while True: 
    user_input = input("User: ")
    if(user_input in ["exit", "end"]):
        break
    else: 
        result = app.invoke({
            "messages": [HumanMessage(content=user_input)]
        })

        print(result["messages"][-1].content)  # Print the AI's response