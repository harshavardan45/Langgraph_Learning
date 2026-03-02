from langchain_openai import AzureChatOpenAI
from langgraph.graph import END, StateGraph, add_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.types import Command, interrupt
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from dotenv import load_dotenv
import os
from typing import Annotated, TypedDict

memory = MemorySaver()

load_dotenv()

llm = AzureChatOpenAI(
    api_key = os.getenv("AZURE_OPENAI_API_KEY"),
    model = os.getenv("AZURE_OPENAI_MODEL_NAME"),
    deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT_NAME"),
    api_version = os.getenv("AZURE_OPENAI_VERSION")
)

class State(TypedDict):
    linkedin_topic : str
    generated_post : Annotated[list[str], add_messages]
    human_feedback : Annotated[list[str], add_messages]

def model(state: State) -> State:
    """ Here, we're using the LLM to generate a LinkedIn post with human feedback incorporated """
    linkedin_topic = state["linkedin_topic"]
    feedback = state["human_feedback"] if state["human_feedback"] else ["No feedback provided."]

    # Here, we define the prompt 

    prompt = f"""

        LinkedIn Topic: {linkedin_topic}
        Human Feedback: {feedback[-1] if feedback else "No feedback yet"}

        Generate a structured and well-written LinkedIn post based on the given topic.

        Consider previous human feedback to refine the reponse. 
    """

    response = llm.invoke([
        SystemMessage(content="You are a LinkedIn post generator."),
        HumanMessage(content=prompt)
    ])

    generated_post = response.content


    return {
        "generated_post": [AIMessage(content=generated_post)],
        "human_feedback": feedback
    }

def human_feedback(state: State) -> State:
    generated_post = state["generated_post"][-1].content
    print(f"[human_node] Generated LinkedIn post: {generated_post}")
    feedback = interrupt({})
    
    print(f"[human_node] Received human feedback: {feedback}")

    if feedback == "done":
        print("The final post is ready.")
        print(generated_post)
        return Command(update={'human_feedback':state["human_feedback"]+['finalised']},goto=END)
    
    return Command(update={'human_feedback':state["human_feedback"]+[feedback]},goto="model_node")

# Building the state graph
graph = StateGraph(State)

graph.add_node("model_node", model)
graph.add_node("human_node", human_feedback)

graph.set_entry_point("model_node")

graph.add_edge("model_node", "human_node")
 
memory = MemorySaver()

app = graph.compile(checkpointer=memory)

config = {
    "configurable":
    {
        "thread_id":1
    }
}

# From the chunks we're gonna get every single event, we're gonna look at node_id and if it is "__interrupt__" we will ask for human feedback
# If the user provides feedback, we will resume the graph execution with the user's feedback
for chunk in app.stream({
    "linkedin_topic": "How to effectively use AI in your daily work",
    "generated_post": [],
    "human_feedback": []
}, config=config):
    for node_id, value in chunk.items():
        #  If we reach an interrupt, continuously ask for human feedback

        if(node_id == "__interrupt__"):
            while True: 
                user_feedback = input("Provide feedback (or type 'done' when finished): ")

                # Resume the graph execution with the user's feedback
                app.invoke(Command(resume=user_feedback), config=config)

                # Exit loop if user says done
                if user_feedback.lower() == "done":
                    break