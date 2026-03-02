from fastapi import FastAPI
from pydantic import BaseModel
from langchain_core.messages import HumanMessage

from agent import search_app

app = FastAPI()

class BotMessage(BaseModel):
    messages: str

@app.post("/query")
def query_bot(message: BotMessage):
    response = search_app.invoke({"messages": [HumanMessage(content=message.messages)]})
    return {"response": response["messages"][-1].content}

@app.get("/")
def read_root():
    return {"message": "Welcome to the Multi-Agent FastAPI!"}