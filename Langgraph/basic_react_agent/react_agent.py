from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.agents import initialize_agent, tool
from langchain_tavily import TavilySearch
import datetime
import os

# Load environment variables
load_dotenv()

# Ensure API keys are set
assert os.getenv("GOOGLE_API_KEY"), "Missing GOOGLE_API_KEY"
assert os.getenv("TAVILY_API_KEY"), "Missing TAVILY_API_KEY"

# Initialize LLM
llm = ChatGoogleGenerativeAI(model="gemini-1.5-pro")

# Initialize Tavily search tool
search_tool = TavilySearch(search_depth="basic")

# Define custom tool
@tool
def get_system_time(format: str = "%Y-%m-%d %H:%M:%S"):
    """Returns the current date and time in the specified format."""
    current_time = datetime.datetime.now()
    return current_time.strftime(format)

# Combine tools
tools = [get_system_time]

# Initialize agent
agent = initialize_agent(
    tools=tools,
    llm=llm,
    agent="zero-shot-react-description",
    verbose=True
)

# Invoke agent
agent.invoke("When was SpaceX's last launch and how many days ago was that from this instant?")