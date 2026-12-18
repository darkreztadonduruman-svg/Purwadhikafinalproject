import os
import io
import sqlite3
from typing import TypedDict, Optional, List, Dict, Any
import json

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from google import genai
from google.genai import types
from qdrant_client import QdrantClient
from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from pypdf import PdfReader
from docx import Document

# ==========================================
# 1. CONFIGURATION & CLIENT INITIALIZATION
# ==========================================
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    raise RuntimeError("GEMINI_API_KEY environment variable is required.")

DB_PATH = os.environ.get("DB_PATH", "jobs.db")
QDRANT_PATH = os.environ.get("QDRANT_PATH", "qdrant_db")
QDRANT_URL = os.environ.get("QDRANT_URL")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY")
COLLECTION_NAME = "indonesian_jobs"

ai_client = genai.Client(api_key=GEMINI_API_KEY)


class DirectGeminiLLM:
    def __init__(self, client, model_name: str):
        self.client = client
        self.model_name = model_name

    def invoke(self, messages):
        prompt_parts = [m.content for m in messages if hasattr(m, "content")]
        full_prompt = "\n\n".join(prompt_parts)
        return self.client.models.generate_content(
            model=self.model_name,
            contents=full_prompt,
        )

llm = DirectGeminiLLM(ai_client, "gemini-3.5-flash-lite")


if QDRANT_URL:
    qdrant = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
else:
    qdrant = QdrantClient(path=QDRANT_PATH)


# ==========================================
# 2. HELPER TOOLS (SQL, QDRANT & CV PARSER)
# ==========================================
def embed_query(text: str) -> List[float]:
    response = ai_client.models.embed_content(
        model="gemini-embedding-001",
        contents=text,
        config=types.EmbedContentConfig(output_dimensionality=768),
    )
    return response.embeddings[0].values


def search_qdrant_jobs(query_text: str, top_k: int = 5) -> List[Dict[str, Any]]:
    vector = embed_query(query_text)
    results = qdrant.query_points(
        collection_name=COLLECTION_NAME,
        query=vector,
        limit=top_k,
    ).points
    hits = []
    for hit in results:
        payload = hit.payload or {}
        hits.append({
            "score": round(hit.score, 4),
            "job_id": payload.get("job_id"),
            "job_title": payload.get("job_title"),
            "company_name": payload.get("company_name"),
            "location": payload.get("location"),
            "work_arrangement": payload.get("work_arrangement"),
            "work_type": payload.get("work_type"),
            "salary": payload.get("salary"),
            "text": payload.get("text", ""),
        })
    return hits


def run_readonly_sql(sql_query: str) -> List[Dict[str, Any]]:
    cleaned = sql_query.strip().rstrip(";")
    if not cleaned.lower().startswith("select"):
        raise ValueError("Only SELECT queries are allowed for safety.")
    forbidden = ["drop ", "delete ", "update ", "insert ", "alter ", "pragma ", "attach "]
    if any(word in cleaned.lower() for word in forbidden):
        raise ValueError("Unsafe SQL keyword detected.")

    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    try:
        cursor = conn.cursor()
        cursor.execute(cleaned)
        rows = cursor.fetchall()
        return [dict(row) for row in rows[:50]]
    finally:
        conn.close()


def extract_cv_text(filename: str, file_bytes: bytes) -> str:
    lower_name = filename.lower()
    if lower_name.endswith(".pdf"):
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    elif lower_name.endswith(".docx"):
        doc = Document(io.BytesIO(file_bytes))
        return "\n".join(p.text for p in doc.paragraphs).strip()
    elif lower_name.endswith(".txt"):
        return file_bytes.decode("utf-8", errors="ignore").strip()
    raise ValueError("Unsupported file format. Please upload a PDF, DOCX, or TXT file.")


def get_text(res) -> str:
    if hasattr(res, "text") and res.text is not None:
        return res.text
    return str(res)


# ==========================================
# 3. MULTI-AGENT GRAPH (LANGGRAPH)
# ==========================================
class AgentState(TypedDict):
    user_message: str
    cv_context: Optional[str]
    route: str
    sql_query: Optional[str]
    retrieved_jobs: List[Dict[str, Any]]
    final_answer: str


def supervisor_node(state: AgentState) -> AgentState:
    has_cv = bool(state.get("cv_context"))
    prompt = f"""You are a Supervisor Router for an Indonesian Job Market AI Assistant.
Classify the user's message into EXACTLY ONE of these 4 routes:
- SQL: Counting jobs, averages, min/max salaries, comparisons, filtering by location/work_arrangement/work_type, or dataset statistics.
- RAG: Searching jobs by skills, tech stack, job descriptions, responsibilities, or semantic similarity.
- CAREER: Resume/CV review, career advice, skill gap analysis, or recommending jobs based on the user's uploaded CV (User currently has uploaded CV: {has_cv}).
- GENERAL: Greetings, general questions about how the assistant works, or off-topic chat.

Reply with ONLY ONE WORD: SQL, RAG, CAREER, or GENERAL.

User message: {state['user_message']}"""

    res = llm.invoke([HumanMessage(content=prompt)])
    decision = get_text(res).strip().upper()
    if "SQL" in decision:
        route = "SQL"
    elif "CAREER" in decision:
        route = "CAREER"
    elif "RAG" in decision:
        route = "RAG"
    else:
        route = "GENERAL"
    return {**state, "route": route}


def sql_agent_node(state: AgentState) -> AgentState:
    sql_prompt = f"""You are a SQLite Expert for an Indonesian Job Market database.
Generate ONLY a valid SQLite SELECT query (no markdown, no explanation) for table `jobs`.

Columns in `jobs`:
- job_id (INTEGER)
- job_title (TEXT)
- company_name (TEXT)
- location (TEXT, e.g. 'Jakarta Selatan', 'Bandung', 'Remote', 'Surabaya')
- work_arrangement (TEXT: 'On-site', 'Hybrid', 'Remote')
- work_type (TEXT: 'Full time', 'Contract', 'Part time', 'Internship')
- salary (TEXT, raw salary string)
- salary_min (INTEGER, monthly IDR, may be NULL)
- salary_max (INTEGER, monthly IDR, may be NULL)

Rules:
1. Only generate SELECT statements.
2. Always include `LIMIT 15` unless doing an aggregation (COUNT, AVG, MIN, MAX, GROUP BY).
3. Use `LIKE '%keyword%'` for text searches on `job_title`, `company_name`, or `location`.
4. When calculating AVG, MIN, or MAX salary, add `WHERE salary_min IS NOT NULL`.

User Question: {state['user_message']}"""

    sql_res = llm.invoke([HumanMessage(content=sql_prompt)])
    raw_sql = get_text(sql_res).strip().replace("```sql", "").replace("```", "").strip()

    try:
        rows = run_readonly_sql(raw_sql)

        answer_prompt = f"""You are a helpful Indonesian Job Market Data Analyst.
Answer the user's question clearly based ONLY on the SQL query results below.
Format salaries in Rupiah (IDR) cleanly if present. Respond in the same language the user used (Indonesian or English).

User Question: {state['user_message']}
SQL Executed: {raw_sql}
SQL Results: {json.dumps(rows, ensure_ascii=False)}"""

        final_res = llm.invoke([HumanMessage(content=answer_prompt)])
        return {
            **state,
            "sql_query": raw_sql,
            "retrieved_jobs": rows[:10],
            "final_answer": get_text(final_res),
        }
    except Exception as e:
        fallback_jobs = search_qdrant_jobs(state["user_message"], top_k=5)
        fallback_prompt = f"""SQL execution encountered an issue ({e}), so I searched relevant job postings instead.
Summarize these matching jobs to help answer the user's question in the same language they used:
User Question: {state['user_message']}
Jobs: {json.dumps(fallback_jobs, ensure_ascii=False)}"""
        final_res = llm.invoke([HumanMessage(content=fallback_prompt)])
        return {
            **state,
            "sql_query": f"-- Error: {e}\n{raw_sql}",
            "retrieved_jobs": fallback_jobs,
            "final_answer": get_text(final_res),
        }


def rag_agent_node(state: AgentState) -> AgentState:
    jobs = search_qdrant_jobs(state["user_message"], top_k=5)
    prompt = f"""You are an Indonesian Job Search Specialist.
Using ONLY the retrieved job postings below, recommend and explain the best matching opportunities for the user.
Highlight job title, company, location, work arrangement, salary (if available), and key skills.
Respond in the same language the user used (Indonesian or English).

User Query: {state['user_message']}
Retrieved Jobs: {json.dumps(jobs, ensure_ascii=False)}"""

    res = llm.invoke([HumanMessage(content=prompt)])
    return {**state, "retrieved_jobs": jobs, "final_answer": get_text(res)}


def career_agent_node(state: AgentState) -> AgentState:
    cv_text = state.get("cv_context") or ""
    search_query = f"{state['user_message']} {cv_text[:1000]}".strip()
    jobs = search_qdrant_jobs(search_query, top_k=5)

    prompt = f"""You are a Senior Career Consultant for the Indonesian tech & corporate job market.
Provide personalized career advice, skill-gap recommendations, and job matching based on the candidate's CV (if provided) and the retrieved job openings.
Respond in the same language the user used (Indonesian or English).

Candidate CV Context:
{cv_text if cv_text else 'No CV uploaded yet. Encourage the user to upload their CV in the sidebar for tailored matching.'}

User Question: {state['user_message']}
Top Matching Job Openings: {json.dumps(jobs, ensure_ascii=False)}"""

    res = llm.invoke([HumanMessage(content=prompt)])
    return {**state, "retrieved_jobs": jobs, "final_answer": get_text(res)}


def general_node(state: AgentState) -> AgentState:
    prompt = """You are a friendly AI Career & Indonesian Job Market Assistant.
Briefly introduce what you can help with:
1. Searching job statistics, locations, work arrangements (Remote/Hybrid), and salary ranges via SQL.
2. Finding specific job postings by skills and descriptions via RAG.
3. Reviewing uploaded CVs to recommend matching jobs and give career consultation.
Respond in the same language the user used."""
    res = llm.invoke([SystemMessage(content=prompt), HumanMessage(content=state["user_message"])])
    return {**state, "final_answer": get_text(res)}


def route_selector(state: AgentState) -> str:
    return state["route"]


workflow = StateGraph(AgentState)
workflow.add_node("supervisor", supervisor_node)
workflow.add_node("SQL", sql_agent_node)
workflow.add_node("RAG", rag_agent_node)
workflow.add_node("CAREER", career_agent_node)
workflow.add_node("GENERAL", general_node)

workflow.set_entry_point("supervisor")
workflow.add_conditional_edges(
    "supervisor",
    route_selector,
    {
        "SQL": "SQL",
        "RAG": "RAG",
        "CAREER": "CAREER",
        "GENERAL": "GENERAL",
    },
)
workflow.add_edge("SQL", END)
workflow.add_edge("RAG", END)
workflow.add_edge("CAREER", END)
workflow.add_edge("GENERAL", END)

agent_app = workflow.compile()


# ==========================================
# 4. FASTAPI REST API ENDPOINTS
# ==========================================
app = FastAPI(title="Indonesian Job Multi-Agent AI API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatRequest(BaseModel):
    message: str
    cv_context: Optional[str] = None


class ChatResponse(BaseModel):
    answer: str
    agent_used: str
    sql_query: Optional[str] = None
    retrieved_jobs: List[Dict[str, Any]] = []


@app.get("/")
def health_check():
    return {"status": "healthy", "service": "Indonesian Job Multi-Agent AI"}


@app.get("/stats")
def dataset_stats():
    """Returns summary metrics from SQLite for the Streamlit dashboard."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    total_jobs = cursor.execute("SELECT COUNT(*) FROM jobs").fetchone()[0]
    remote_jobs = cursor.execute("SELECT COUNT(*) FROM jobs WHERE work_arrangement = 'Remote'").fetchone()[0]
    hybrid_jobs = cursor.execute("SELECT COUNT(*) FROM jobs WHERE work_arrangement = 'Hybrid'").fetchone()[0]
    with_salary = cursor.execute("SELECT COUNT(*) FROM jobs WHERE salary_min IS NOT NULL").fetchone()[0]
    conn.close()
    return {
        "total_jobs": total_jobs,
        "remote_jobs": remote_jobs,
        "hybrid_jobs": hybrid_jobs,
        "jobs_with_salary": with_salary,
    }


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest):
    try:
        initial_state: AgentState = {
            "user_message": req.message,
            "cv_context": req.cv_context,
            "route": "",
            "sql_query": None,
            "retrieved_jobs": [],
            "final_answer": "",
        }
        result = agent_app.invoke(initial_state)
        return ChatResponse(
            answer=result["final_answer"],
            agent_used=result["route"],
            sql_query=result.get("sql_query"),
            retrieved_jobs=result.get("retrieved_jobs", []),
        )
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload-cv")
async def upload_cv_endpoint(file: UploadFile = File(...)):
    """Extracts CV text, matches top 5 jobs in Qdrant, and returns initial recommendations."""
    try:
        content = await file.read()
        cv_text = extract_cv_text(file.filename, content)
        if len(cv_text) < 30:
            raise HTTPException(status_code=400, detail="Could not extract enough text from the uploaded CV.")

        matched_jobs = search_qdrant_jobs(cv_text[:2000], top_k=5)
        jobs_summary = "\n\n".join(
            f"- {j['job_title']} at {j['company_name']} ({j['location']}, {j['work_arrangement']}) | Salary: {j['salary']} | Match Score: {j['score']}"
            for j in matched_jobs
        )

        prompt = f"""Analyze this candidate's CV and summarize (in the same language as the CV, Indonesian or English):
1. Candidate's core skills, experience level, and strongest domain.
2. Why the top 5 matched jobs below are suitable for them.
3. 2-3 quick tips to strengthen their profile.

CV Text:
{cv_text[:4000]}

Top 5 Matched Jobs:
{jobs_summary}"""

        analysis = get_text(llm.invoke([HumanMessage(content=prompt)]))
        return {
            "filename": file.filename,
            "cv_text": cv_text,
            "initial_analysis": analysis,
            "matched_jobs": matched_jobs,
        }
    except ValueError as ve:
        raise HTTPException(status_code=400, detail=str(ve))
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=str(e))
