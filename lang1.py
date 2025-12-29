import os
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent
from dotenv import load_dotenv
import requests 
import feedparser
from langchain.agents import create_agent

load_dotenv()
# Set your API key
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# Define a tool
@tool
def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

@tool
def get_wikipedia_data(inputs: str) -> str:
    """Get data from wiki for a given string."""
    return f"the result from wiki  is  {inputs}!"

@tool
def get_data_from_arxiv(inputs: str) -> str:
    """Get research related information arxiv ."""

    """Search arXiv for papers by keyword."""
    url = f"https://export.arxiv.org/api/query?search_query=all:{inputs}&start=0&max_results=3"
    response = requests.get(url)
    feed = feedparser.parse(response.text)

    results = []
    for entry in feed.entries:
        title = entry.title
        authors = ", ".join([author.name for author in entry.authors])
        published = entry.published
        link = entry.link
        results.append(f"{title} ({published}) by {authors}\n{link}")

    return "\n\n".join(results) if results else "No papers found."

# Initialize the model
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
# Create the agent using LangGraph
agent_executor = create_agent(llm, [get_weather,get_wikipedia_data,get_data_from_arxiv])
# Run the agent
response = agent_executor.invoke({"messages": [("human", "pull me data from arxiv on this topic - Electrical Control of Optically Active Single Spin Qubits in ZnSe")]})
# Print the final response
print(response["messages"][-1].content)