from typing import TypedDict, List, Dict, Any
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
import json
import os
from dotenv import load_dotenv
load_dotenv()

# ============================================================================
# Step 1: Define State - What information flows through the graph
# ============================================================================

class ChatState(TypedDict):
    """State holds all information as it flows through the graph"""
    user_input: str
    selected_tool: str
    tool_result: Dict[str, Any]
    final_response: str


# ============================================================================
# Step 2: Define Available Tools - What actions the bot can take
# ============================================================================

def web_search_tool(state: ChatState) -> Dict[str, Any]:
    """Simulates searching the web"""
    query = state['user_input']
    return {
        'status': 'success',
        'data': f"Search results for: {query}",
        'sources': ['example.com', 'info.org']
    }

def calculator_tool(state: ChatState) -> Dict[str, Any]:
    """Simulates doing math calculations"""
    return {
        'status': 'success',
        'data': f"Calculating: {state['user_input']}",
        'result': 42  # Placeholder
    }

def database_tool(state: ChatState) -> Dict[str, Any]:
    """Simulates querying a database"""
    return {
        'status': 'success',
        'data': f"Database query for: {state['user_input']}",
        'records': [{'id': 1, 'name': 'Sample Record'}]
    }


# ============================================================================
# Step 3: Router - Decides which tool to use based on user input
# ============================================================================

def intelligent_router(state: ChatState, llm: ChatOpenAI) -> ChatState:
    """Uses LLM to decide which tool to use"""
    
    prompt = f"""You are a routing assistant. Analyze the user's query and select ONE tool.

Available tools:
- web_search: For searching information, news, or general queries
- calculator: For math calculations and number operations  
- database: For looking up customer records or organizational data

User query: {state['user_input']}

Respond with ONLY valid JSON in this format:
{{
    "selected_tool": "tool_name",
    "reason": "why you chose this tool"
}}
"""
    
    try:
        response = llm.invoke(prompt)
        content = response.content.strip()
        
        # Clean up JSON formatting if needed
        if content.startswith('```json'):
            content = content.replace('```json', '').replace('```', '').strip()
        
        decision = json.loads(content)
        state['selected_tool'] = decision['selected_tool']
        print(f"🔀 Router selected: {decision['selected_tool']} - {decision['reason']}")
        
    except Exception as e:
        print(f"⚠️ Router error: {e}, defaulting to web_search")
        state['selected_tool'] = 'web_search'
    
    return state


# ============================================================================
# Step 4: Tool Executor - Runs the selected tool
# ============================================================================

def execute_tool(state: ChatState) -> ChatState:
    """Execute the tool selected by the router"""
    
    # Map tool names to functions
    tools = {
        'web_search': web_search_tool,
        'calculator': calculator_tool,
        'database': database_tool
    }
    
    tool_name = state['selected_tool']
    print(f"⚙️ Executing tool: {tool_name}")
    
    if tool_name in tools:
        state['tool_result'] = tools[tool_name](state)
    else:
        state['tool_result'] = {'status': 'error', 'message': 'Tool not found'}
    
    return state


# ============================================================================
# Step 5: Response Generator - Creates final answer for user
# ============================================================================

def generate_response(state: ChatState, llm: ChatOpenAI) -> ChatState:
    """Use LLM to create a natural response from tool results"""
    
    prompt = f"""You are a helpful assistant. Create a natural response to the user.

User asked: {state['user_input']}

Tool used: {state['selected_tool']}
Tool result: {json.dumps(state['tool_result'], indent=2)}

Create a friendly, helpful response:"""
    
    try:
        response = llm.invoke(prompt)
        state['final_response'] = response.content.strip()
    except Exception as e:
        state['final_response'] = f"I had trouble processing your request: {e}"
    
    return state


# ============================================================================
# Step 6: Build the Graph - Connect everything together
# ============================================================================

def build_chatbot_graph(llm: ChatOpenAI) -> StateGraph:
    """Build the LangGraph workflow"""
    
    # Create the graph
    graph = StateGraph(ChatState)
    
    # Add nodes (processing steps)
    graph.add_node("route", lambda s: intelligent_router(s, llm))
    graph.add_node("execute", execute_tool)
    graph.add_node("respond", lambda s: generate_response(s, llm))
    
    # Connect the nodes (define the flow)
    graph.set_entry_point("route")      # Start here
    graph.add_edge("route", "execute")   # route → execute
    graph.add_edge("execute", "respond") # execute → respond
    graph.add_edge("respond", END)       # respond → END
    
    return graph.compile()


# ============================================================================
# Step 7: Main Chatbot Class - Easy to use interface
# ============================================================================
keys= os.getenv("OPENAI_API_KEY")
class SimpleChatbot:
    """Simple chatbot that routes queries to appropriate tools"""
    
    def __init__(self):
        self.llm = ChatOpenAI(model="gpt-4o-mini", temperature=0,api_key=keys )
        self.graph = build_chatbot_graph(self.llm)
    
    def chat(self, user_input: str) -> str:
        """Send a message and get a response"""
        
        # Create initial state
        initial_state = {
            "user_input": user_input,
            "selected_tool": "",
            "tool_result": {},
            "final_response": ""
        }
        
        # Run through the graph
        print(f"\n{'='*60}")
        print(f"💬 User: {user_input}")
        print(f"{'='*60}")
        
        result = self.graph.invoke(initial_state)
        
        print(f"✅ Response generated")
        print(f"{'='*60}\n")
        
        return result['final_response']


# ============================================================================
# Step 8: Example Usage
# ============================================================================

def main():
    """Demo the chatbot with example queries"""
    
    # Create chatbot
    bot = SimpleChatbot()
    
    # Test with different types of queries
    test_queries = [
        "What's the latest news on AI?",
        "Calculate 125 * 48",
        "Find customer records for Alice"
    ]
    
    print("\n🤖 SIMPLE AGENTIC CHATBOT DEMO")
    print("="*60)
    
    for query in test_queries:
        response = bot.chat(query)
        print(f"🤖 Bot: {response}\n")
    
    # Show the graph structure
    print("\n📊 Graph Structure:")
    print("="*60)
    try:
        print(bot.graph.get_graph().draw_ascii())
    except:
        print("route → execute → respond → END")


if __name__ == "__main__":
    main()