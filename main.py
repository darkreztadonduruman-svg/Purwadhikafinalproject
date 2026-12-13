import os
import sqlite3
from typing import Annotated, Literal, Sequence
from typing_extensions import TypedDict
from pydantic import BaseModel, Field

from fastapi import FastAPI, HTTPException
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, START, END
from langgraph.graph.message import add_messages
from langgraph.prebuilt import create_react_agent

from google import genai
from google.genai import types
from qdrant_client import QdrantClient

# =====================================================================
# 1. ENVIRONMENT & CLIENT INITIALIZATION
# =====================================================================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
QDRANT_URL = os.environ.get("QDRANT_URL", "")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY", "")

SQLITE_DB_PATH = "jobs.db"
QDRANT_COLLECTION = "indonesian_jobs"
EMBEDDING_DIM = 768

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash",
    temperature=0.0,
    google_api_key=GEMINI_API_KEY
)

ai_client = genai.Client(api_key=GEMINI_API_KEY)
qdrant_client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# =====================================================================
# 2. DEFINE TOOLS FOR RAG AGENT & SQL AGENT
# =====================================================================

@tool
def search_jobs_rag(query: str) -> str:
    """
    Search Indonesian job descriptions, required skills, responsibilities, and qualifications 
    from Qdrant Cloud. Use this for semantic search, skill requirements, or job recommendations.
    """
    try:
        emb_response = ai_client.models.embed_content(
            model="gemini-embedding-001",
            contents=query,
            config=types.EmbedContentConfig(output_dimensionality=EMBEDDING_DIM)
        )
        query_vector = emb_response.embeddings[0].values

        hits = qdrant_client.query_points(
            collection_name=QDRANT_COLLECTION,
            query=query_vector,
            limit=5
        ).points

        if not hits:
            return "No matching job postings found in Qdrant."

        results = []
        for hit in hits:
            payload = hit.payload or {}
            results.append(
                f"--- Match Score: {hit.score:.2f} (Job ID: {payload.get('job_id')}) ---\n"
                f"{payload.get('text', '')}"
            )
        return "\n\n".join(results)
    except Exception as e:
        return f"Qdrant Search Error: {str(e)}"


@tool
def execute_jobs_sql(sql_query: str) -> str:
    """
    Execute a read-only SELECT SQL query on SQLite database 'jobs.db' (table: 'jobs').
    Use this for counting jobs, filtering by location/salary/work_arrangement, or calculating averages.
    """
    if not sql_query.strip().upper().startswith("SELECT"):
        return "Error: Only SELECT queries are permitted."

    try:
        conn = sqlite3.connect(SQLITE_DB_PATH)
        cursor = conn.cursor()
        cursor.execute(sql_query)
        rows = cursor.fetchall()
        col_names = [description[0] for description in cursor.description]
        conn.close()

        if not rows:
            return "Query executed successfully, but returned 0 rows."

        formatted = [" | ".join(col_names)]
        for row in rows[:25]:
            formatted.append(" | ".join(str(val) for val in row))
        return "\n".join(formatted)
    except Exception as e:
        return f"SQLite Execution Error: {str(e)}"

# =====================================================================
# 3. DEFINE MULTI-AGENT ARCHITECTURE (SUPERVISOR + RAG + SQL)
# =====================================================================

class AgentState(TypedDict):
    messages: Annotated[Sequence[BaseMessage], add_messages]
    next_agent: str

class RouteDecision(BaseModel):
    next_agent: Literal["rag_agent", "sql_agent", "general_chat"] = Field(
        description=(
            "Route to 'sql_agent' for quantitative queries (counts, salary ranges, locations, work_type, work_arrangement), "
            "'rag_agent' for qualitative queries (job responsibilities, required skills, tech stack, job recommendations), "
            "or 'general_chat' for greetings/general questions."
        )
    )

def supervisor_node(state: AgentState):
    """Agent Utama: Routes incoming requests to the appropriate specialist agent."""
    system_prompt = (
        "You are the Main Supervisor Agent (Agent Utama) for an Indonesian Job Market AI Assistant.\n"
        "Route the user's request to the right specialist:\n"
        "- 'sql_agent': Questions asking for numbers, counts, top companies, salary comparisons, "
        "filtering by city/location, work_type (Full-time/Contract), or work_arrangement (Remote/Hybrid/On-site).\n"
        "- 'rag_agent': Questions asking about required skills, qualifications, job descriptions, "
        "responsibilities, or matching a candidate's background to suitable roles.\n"
        "- 'general_chat': Greetings or general questions about how this assistant works."
    )
    router_llm = llm.with_structured_output(RouteDecision)
    decision = router_llm.invoke([SystemMessage(content=system_prompt)] + list(state["messages"]))
    return {"next_agent": decision.next_agent}

# Specialist 1: RAG Agent
rag_agent_executor = create_react_agent(
    llm,
    tools=[search_jobs_rag],
    prompt=(
        "You are the RAG Specialist Agent. Use `search_jobs_rag` to retrieve relevant Indonesian job postings. "
        "Cite the Job Title, Company Name, Location, and Salary (if available) when summarizing skills or recommending jobs."
    )
)

def rag_node(state: AgentState):
    result = rag_agent_executor.invoke({"messages": state["messages"]})
    return {"messages": [result["messages"][-1]]}

# Specialist 2: SQL Agent (Tailored exactly to your Phase 1 Part 2 schema!)
sql_schema_prompt = """
You are the SQL Specialist Agent for SQLite database 'jobs.db'.
Table Name: `jobs`
Columns:
- `job_id` (INTEGER): Unique ID
- `job_title` (TEXT): Official job title (use LIKE '%keyword%' for flexible matching)
- `company_name` (TEXT): Hiring company name
- `location` (TEXT): City or region (e.g., 'Jakarta', 'Bandung', 'Surabaya')
- `work_arrangement` (TEXT): Exact values are 'Remote', 'Hybrid', or 'On-site'
- `work_type` (TEXT): Employment type (e.g., 'Full-time', 'Contract', 'Internship', 'Part-time')
- `salary` (TEXT): Raw salary text
- `salary_min` (INTEGER / NULL): Minimum monthly salary in IDR (e.g., 10000000 for 10 juta)
- `salary_max` (INTEGER / NULL): Maximum monthly salary in IDR

Rules:
1. Always execute valid SQLite SELECT queries using `execute_jobs_sql`.
2. When calculating salary averages or filtering salaries, add `WHERE salary_min IS NOT NULL`.
3. Use `LOWER(job_title) LIKE '%...%'` or `LOWER(location) LIKE '%...%'` for case-insensitive searches.
4. Present results clearly to the user (format IDR currency nicely, e.g., Rp 10.000.000).
"""

sql_agent_executor = create_react_agent(
    llm,
    tools=[execute_jobs_sql],
    prompt=sql_schema_prompt
)

def sql_node(state: AgentState):
    result = sql_agent_executor.invoke({"messages": state["messages"]})
    return {"messages": [result["messages"][-1]]}

# Specialist 3: General Chat
def general_chat_node(state: AgentState):
    response = llm.invoke(
        [SystemMessage(content="You are an Indonesian Job Market AI Assistant. Briefly explain that you can analyze job statistics/salaries via SQL and search job descriptions/skills via RAG.")]
        + list(state["messages"])
    )
    return {"messages": [response]}

# Compile LangGraph Workflow
workflow = StateGraph(AgentState)
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("rag_agent", rag_node)
workflow.add_node("sql_agent", sql_node)
workflow.add_node("general_chat", general_chat_node)

workflow.add_edge(START, "supervisor")
workflow.add_conditional_edges(
    "supervisor",
    lambda state: state["next_agent"],
    {
        "rag_agent": "rag_agent",
        "sql_agent": "sql_agent",
        "general_chat": "general_chat"
    }
)
workflow.add_edge("rag_agent", END)
workflow.add_edge("sql_agent", END)
workflow.add_edge("general_chat", END)

multi_agent_app = workflow.compile()

# =====================================================================
# 4. FASTAPI REST API (FOR DOCKER & GCP CLOUD RUN)
# =====================================================================
app = FastAPI(title="Indonesian Jobs Multi-Agent API", version="1.0")

class ChatRequest(BaseModel):
    query: str

class ChatResponse(BaseModel):
    answer: str
    routed_to: str

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "sqlite_db_found": os.path.exists(SQLITE_DB_PATH),
        "qdrant_collection": QDRANT_COLLECTION
    }

@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(request: ChatRequest):
    try:
        initial_state = {"messages": [HumanMessage(content=request.query)], "next_agent": ""}
        final_state = multi_agent_app.invoke(initial_state)
        ai_reply = final_state["messages"][-1].content
        return ChatResponse(
            answer=str(ai_reply),
            routed_to=final_state.get("next_agent", "unknown")
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
