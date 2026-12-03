import os
import json
from typing import List, Dict, Any
from pydantic import BaseModel,Field
from langchain.agents import create_agent
from dotenv import load_dotenv
from langchain.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
# from tavily import TavilyClient
from langchain_tavily import TavilySearch


load_dotenv()

class Sourse(BaseModel):
    """Schema for a source of information"""
    url:str=Field(description="The url of the source")

class AgentResponse(BaseModel):
    """Schema for the response of the agent"""
    answer:str=Field(description="The answer of the agent")
    sources:List[Sourse]=Field(default_factory=list, description="The sources of the answer")
# tavily=TavilyClient();

# @tool
# def search(query: str) -> str:
#     """Tool that search over internet
#     ARGS:
#         query: str: The query to search
#     Returns:
#         str: The search results
#     """
#     print(f"Searching for: {query}")
#     result = tavily.search(query=query)

#     return json.dumps(result, indent=2)
llm=ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")
tools = [TavilySearch()]
agent = create_agent(model=llm, tools=tools,response_format=AgentResponse)

def main():
    print("Hii")
    result=agent.invoke({"messages": [HumanMessage(content="Search 10 AI mern stack developer 5 yoe jobs in chennai")]})
    print(result)

if __name__ == "__main__":
    main()