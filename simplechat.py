import streamlit as st
import re
import os
import openai
from dotenv import load_dotenv
from PIL import Image
import tempfile
import pandas as pd
from langchain_openai import ChatOpenAI
from langchain_core.tools import tool
#from langgraph.prebuilt import create_react_agent
import requests 
import feedparser
from langchain.agents import create_agent


load_dotenv()
openai.api_key = os.getenv("OPENAI_API_KEY")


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

def simple_function(user_prompt):
    numbers = re.findall(r'\d+', user_prompt)
    nums = list(map(int, numbers))
    if len(nums) >= 2:
        result = nums[0] * nums[1]
        return f"{nums[0]} * {nums[1]} = {result}"
    else:
        return "Not enough numbers found"

def llm_function(user_prompt): 
    # Build messages list with history + new user prompt
    messages = [{"role": "system", "content": "You are a helpful assistant."}] + st.session_state.chat_history + [
        {"role": "user", "content": user_prompt}
    ]

    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages
    )

    # Access content correctly
    response_llm = response.choices[0].message.content
    
    return response_llm


st.set_page_config(page_title="Simple chat window", layout="centered")
st.title("🤖 🗣️💬 Simple GenAI chat")
st.markdown("Type a message to update the database or ask a question.")

# Initialize chat history in session state
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display all previous messages
for message in st.session_state.chat_history:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Get user input
user_prompt = st.chat_input("Type your message")  

if user_prompt:
    # Display user message immediately
    with st.chat_message("user"):
        st.markdown(user_prompt)
    
    # Add user message to chat history
    st.session_state.chat_history.append(
        {"role": "user", "content": user_prompt}
    )
    
    # Get assistant response
    with st.spinner("Thinking..."):
        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)       
        agent_executor = create_agent(llm, [get_weather,get_wikipedia_data,get_data_from_arxiv])
        response_format = agent_executor.invoke({"messages": [("human", user_prompt)]})
        response= response_format["messages"][-1].content
    
    # Display assistant response
    with st.chat_message("assistant"):
        st.markdown(response)
    
    # Add assistant response to chat history
    st.session_state.chat_history.append(
        {"role": "assistant", "content": response}
    )
else:
    st.warning("Please engter any keywords") 