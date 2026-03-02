from langchain_community.tools import TavilySearchResults
import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from datetime import datetime
from langchain.agents import tool, create_react_agent
from langchain import hub

# Load environment variables from .env file
load_dotenv()

llm = AzureChatOpenAI(
    api_key = os.getenv("AZURE_OPENAI_API_KEY"),
    model = os.getenv("AZURE_OPENAI_MODEL_NAME"),
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_version = os.getenv("AZURE_OPENAI_VERSION")
)

tavily = TavilySearchResults(
    api_key=os.getenv("TAVILY_API_KEY")
)

@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """ Returns the current date and time in the specified format """

    current_time = datetime.now()
    formatted_time = current_time.strftime(format)
    return formatted_time

tools = [tavily, get_system_time]

prompt = hub.pull("hwchase17/react")

react_agent = create_react_agent(tools=tools, llm=llm, prompt=prompt)