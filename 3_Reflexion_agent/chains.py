from langchain_core.messages import HumanMessage
from langchain_openai import AzureChatOpenAI
import os
from dotenv import load_dotenv
from schema import AnswerQuestion, ReviseAnswer
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from datetime import datetime
from langchain_core.output_parsers.openai_tools import PydanticToolsParser

load_dotenv()

# Pydantic parser for the AnswerQuestion model that will be used to parse the output from the LLM.
pydantic_parser = PydanticToolsParser(tools=[AnswerQuestion, ReviseAnswer])

llm = AzureChatOpenAI(
    api_key = os.getenv("AZURE_OPENAI_API_KEY"),
    model = os.getenv("AZURE_OPENAI_MODEL_NAME"),
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_version = os.getenv("AZURE_OPENAI_VERSION")
)

# Actor Agent Prompt 
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are expert AI researcher.
Current time: {time}

1. {first_instruction}
2. Reflect and critique your answer. Be severe to maximize improvement.
3. After the reflection, **list 1-3 search queries separately** for researching improvements. Do not include them inside the reflection.
""",
        ),
        MessagesPlaceholder(variable_name="messages"),
        ("system", "Answer the user's question above using the required format."),
    ]
).partial(time =datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
#The .partial() method in LangChain prompt templates is used to pre-fill certain variables in the template with specific values.
#This lets you set default values for some variables, so you don’t need to provide them every time you invoke the prompt.

first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer"
)

# You define your schema as a Pydantic model, then pass it as a tool to the LLM using 
# llm.bind_tools(tools=[YourModel]) in your chain. This lets the LLM output structured data matching your schema.
first_responder_chain = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion")
# The first_responder_chain combines the prompt template, the LLM, and the Pydantic parser to create a complete chain that can process user queries.
# AnswerQuestion is a Pydantic model that defines the structure of the expected output, which we use it as a tool for the LLM to use.

pydantic_parser = PydanticToolsParser(tools=[AnswerQuestion, ReviseAnswer])

# response = first_responder_chain.invoke({
#     "messages": [HumanMessage(content="What is the impact of AI on society?")]
# })

# print(response)

# Revisor section

revise_instructions = """Revise your previous answer using the new information.
    - You should use the previous critique to add important information to your answer.
        - You MUST include numerical citations in your revised answer to ensure it can be verified.
        - Add a "References" section to the bottom of your answer (which does not count towards the word limit). In form of:
            - [1] https://example.com
            - [2] https://example.com
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words.
"""

revisor_prompt_template = actor_prompt_template.partial(
    first_instruction=revise_instructions
)

# You define your schema as a Pydantic model, then pass it as a tool to the LLM using 
# llm.bind_tools(tools=[YourModel]) in your chain. This lets the LLM output structured data matching your schema.
revisor_chain = revisor_prompt_template | llm.bind_tools(
    tools=[ReviseAnswer], tool_choice="ReviseAnswer")
# The revisor_chain is similar to the first_responder_chain but uses a different set of instructions for revising the previous answer.

