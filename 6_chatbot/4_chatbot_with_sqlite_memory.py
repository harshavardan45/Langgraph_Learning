from langchain_openai import AzureChatOpenAI
from langgraph.graph import StateGraph, END, add_messages
from typing import Annotated, TypedDict
from langchain_core.messages import HumanMessage, AIMessage
from langgraph.checkpoint.sqlite import SqliteSaver
import sqlite3
import os
from dotenv import load_dotenv

load_dotenv()

# If check_same_thread is not set to False. You will get the following error:
# sqlite3.ProgrammingError: SQLite objects created in a thread can only be used in that same thread. The object was created in thread id 15364 and this is thread id 18460.
# why is it important?
# It's a pretty common issue, so basically how langgraph works is that it's going to use 
# multiple threads you know different threads whatever thread is available in order to work 
# with the SQLite database. But SQLite db only prefers to work with the same thread that created it.
sqlite_conn = sqlite3.connect("checkpoint.sqlite", check_same_thread=False)
# It's an in-memory checkpointer that saves the state of the chatbot
# It allows the chatbot to remember previous interactions and continue the conversation
memory = SqliteSaver(sqlite_conn)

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

# Configurable state to allow the chatbot to remember the conversation
# This is useful for maintaining context across multiple interactions
config = {"configurable":
          {
            "thread_id":1
          }
        }

app = graph.compile(checkpointer=memory)

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        print("Thank you for using the chatbot.")
        break
    
    state = app.invoke({"messages": [HumanMessage(content=user_input)]}, config=config)
    print("Bot:", state["messages"][-1].content)
