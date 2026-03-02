from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END, add_messages
from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage, AIMessage

import os
from dotenv import load_dotenv

load_dotenv()

llm = AzureChatOpenAI(
    api_key = os.getenv("AZURE_OPENAI_API_KEY"),
    model = os.getenv("AZURE_OPENAI_MODEL_NAME"),
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_version = os.getenv("AZURE_OPENAI_VERSION")
)

# It's a schema that defines the state of the chatbot
# It includes a list of messages that will be processed by the LLM
class BasicChatbotState(TypedDict):
    messages: Annotated[list, add_messages]

# It's a node that processes user input and generates a response using the LLM
def Chatbot(state: BasicChatbotState) -> BasicChatbotState:
    return{
        "messages": [llm.invoke(state["messages"])]
    }

graph = StateGraph(BasicChatbotState)

graph.add_node("chatbot", Chatbot)
graph.set_entry_point("chatbot")

graph.add_edge("chatbot", END)

app = graph.compile()

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Thank you for using the chatbot.")
        break
    
    state = app.invoke({"messages": [HumanMessage(content=user_input)]})
    print("Bot:", state["messages"][-1].content)
