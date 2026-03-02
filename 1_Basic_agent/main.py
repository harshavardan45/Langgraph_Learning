from langchain_community.tools import TavilySearchResults
import os
from dotenv import load_dotenv
from langchain_openai import AzureChatOpenAI
from langchain.agents import initialize_agent
from datetime import datetime
from langchain.agents import tool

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
def calculate_days_difference(date_format: str = '%Y-%m-%d %H:%M:%S'):
    '''returns the current date in the specified format.'''
    today = datetime.now()
    formatted_date = today.strftime(date_format)
    return formatted_date

tools = [tavily, calculate_days_difference]

agent = initialize_agent(tools=tools, llm=llm, agent_type="zero-shot-react-description", verbose=True)

agent.invoke("When did india won the champions trophy recently in cricket and how many days till today?")