import os
import certifi
import requests
import streamlit as st

from dotenv import load_dotenv

from langchain_ollama import ChatOllama
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langgraph.prebuilt import create_react_agent


# ==========================================
# PAGE CONFIG
# ==========================================

st.set_page_config(
    page_title="AI Agent",
    page_icon="🤖",
    layout="wide"
)

st.title("🤖 AI Agent using LangGraph + Ollama")
st.write("Search the web, get weather updates and chat with a local LLM.")


# ==========================================
# LOAD ENV
# ==========================================

os.environ["SSL_CERT_FILE"] = certifi.where()

load_dotenv()

TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")
WEATHERSTACK_API_KEY = os.getenv("WEATHERSTACK_API_KEY")


# ==========================================
# SEARCH TOOL
# ==========================================

search_tool = TavilySearchResults(
    max_results=3
)


# ==========================================
# WEATHER TOOL
# ==========================================

@tool
def get_weather(city: str) -> str:
    """
    Returns current weather for a city.
    """

    url = (
        "https://api.weatherstack.com/current"
        f"?access_key={WEATHERSTACK_API_KEY}"
        f"&query={city}"
    )

    response = requests.get(url)
    data = response.json()

    if "current" not in data:
        return "Weather not found."

    return (
        f"City: {city}\n"
        f"Temperature: {data['current']['temperature']}°C\n"
        f"Humidity: {data['current']['humidity']}%\n"
        f"Weather: {data['current']['weather_descriptions'][0]}"
    )


# ==========================================
# LLM
# ==========================================

llm = ChatOllama(
    model="qwen2.5:1.5b",
    temperature=0,
    num_ctx=2048,
    num_predict=256
)


# ==========================================
# TOOLS
# ==========================================

tools = [
    search_tool,
    get_weather
]


# ==========================================
# AGENT
# ==========================================

agent = create_react_agent(
    model=llm,
    tools=tools
)


# ==========================================
# CHAT HISTORY
# ==========================================

if "messages" not in st.session_state:
    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================================
# USER INPUT
# ==========================================

prompt = st.chat_input("Ask anything...")


if prompt:

    st.session_state.messages.append(
        {
            "role": "user",
            "content": prompt
        }
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):

        with st.spinner("Thinking..."):

            response = agent.invoke(
                {
                    "messages": [
                        (
                            "user",
                            prompt
                        )
                    ]
                }
            )

            answer = response["messages"][-1].content

            st.markdown(answer)

    st.session_state.messages.append(
        {
            "role": "assistant",
            "content": answer
        }
    )