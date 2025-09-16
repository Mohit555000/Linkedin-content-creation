from langgraph.graph import StateGraph, END
from typing_extensions import TypedDict
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import BaseMessage
from dotenv import load_dotenv
import os
import gspread
from google.oauth2.service_account import Credentials

# Load environment variables from a .env file
load_dotenv()

# --- CONFIGURATION ---
GSHEET_NAME = "Content Creation Sheet"
WORKSHEET_NAME = "Sheet1"
GSHEET_CREDENTIALS_FILE = "snappy-tine-471607-s7-a61b640767be.json"

# --- STATE DEFINITION ---
class State(TypedDict):
    topic: str
    researched_data: str
    draft_post: BaseMessage # The AI-generated message object
    
# --- NODES ---
def research_node(state: State):
    print("--------Node: Researching Topic------")
    topic = state["topic"]
    tavily_tool = TavilySearchResults(max_results=5)
    research_results = tavily_tool.invoke(topic)
    return {"researched_data": research_results}

def draft_post(state: State):
    print("-------------Node: Drafting Post-----------")
    topic = state["topic"]
    researched_data = state["researched_data"]
    
    prompt = ChatPromptTemplate.from_template(
        """You are an expert LinkedIn content creator. Your tone is professional, insightful, and slightly informal.
        
        **Topic:** {topic}
        
        **Research Data:**
        {research}
        
        Based on the topic and research, write a compelling LinkedIn post. The post should be concise, use 2-3 relevant hashtags, and have a clear call to action or a thought-provoking question at the end."""
    )
    
    ## FIX 1: Corrected the model name to a valid one (e.g., gpt-4o-mini).
    llm = ChatOpenAI(model="gpt-4o-mini") 
    chain = prompt | llm
    
    ## FIX 2: The key in invoke() must match the prompt template ('research').
    draft = chain.invoke({"topic": topic, "research": researched_data})
    
    ## The 'draft' is an AIMessage object, not a plain string. We store the whole object.
    return {"draft_post": draft}

# --- GRAPH DEFINITION ---
graphBuilder = StateGraph(State)
graphBuilder.add_node("research_node", research_node)
graphBuilder.add_node("draft_post", draft_post)

## FIX 3: The entry point must match the node name string exactly.
graphBuilder.set_entry_point("research_node") 
graphBuilder.add_edge("research_node", "draft_post")
graphBuilder.add_edge("draft_post", END)
graph = graphBuilder.compile()


# --- GOOGLE SHEETS FUNCTIONS ---
def get_google_sheet_client():
    scopes = [    "https://www.googleapis.com/auth/spreadsheets",
    "https://www.googleapis.com/auth/drive"]
    creds = Credentials.from_service_account_file(GSHEET_CREDENTIALS_FILE, scopes=scopes)
    client = gspread.authorize(creds)
    return client

def get_pending_tasks(worksheet):
    tasks = []
    all_rows = worksheet.get_all_records()
    for idx, row in enumerate(all_rows):
        if row.get("Status") == "Not Created":
            ## FIX 4: The topic is in the "Topic" column, not "Content".
            tasks.append({"row_number": idx + 2, "topic": row.get("Topic")})
    return tasks

def update_sheet_row(worksheet, row_number, content):
    worksheet.update_cell(row_number, 3, content) # Column C for Content
    worksheet.update_cell(row_number, 2, "Created") # Column B for Status
    print(f"Updated row {row_number} with new content and status 'Created'.")


# --- MAIN ORCHESTRATOR LOGIC ---
if __name__ == "__main__":
    print("Starting content creation workflow...")
    try:
        client = get_google_sheet_client()
        spreadsheet = client.open(GSHEET_NAME)
        worksheet = spreadsheet.worksheet(WORKSHEET_NAME)
        print("Successfully connected to Google Sheets.")
    except Exception as e:
        print(f"Error connecting to Google Sheets: {e}")
        exit()

    pending_tasks = get_pending_tasks(worksheet)
    
    if not pending_tasks:
        print("No pending tasks found with status 'Not Created'. Exiting.")
    else:
        print(f"Found {len(pending_tasks)} task(s) to process.")
        for task in pending_tasks:
            topic = task["topic"]
            row = task["row_number"]
            print(f"\nProcessing Topic: '{topic}' from row {row}...")
            
            inputs = {"topic": topic}
            
            ## FIX 5: The compiled graph variable is named 'graph', not 'app'.
            result = graph.invoke(inputs)
            
            ## FIX 6: The LLM returns a message object. We need to get its string content.
            final_content = result.get("draft_post").content if result.get("draft_post") else "Error: No content generated."
            
            update_sheet_row(worksheet, row, final_content)
            
    print("\nWorkflow finished.")