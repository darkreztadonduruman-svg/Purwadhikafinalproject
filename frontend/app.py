import streamlit as st
import requests

# ==========================================
# 1. PAGE CONFIGURATION & SESSION STATE
# ==========================================
st.set_page_config(
    page_title="Indonesian Job AI Multi-Agent",
    page_icon="💼",
    layout="wide"
)

if "messages" not in st.session_state:
    st.session_state.messages = [
        {
            "role": "assistant",
            "content": (
                "Halo! Saya asisten pencari kerja & karir berbasis **Multi-Agent AI**.\n\n"
                "Anda dapat:\n"
                "- **Bertanya statistik, gaji, lokasi, atau tipe kerja** (*SQL Agent*)\n"
                "- **Mencari lowongan berdasarkan skill & deskripsi** (*RAG Agent*)\n"
                "- **Mengunggah CV (PDF/DOCX/TXT) di sidebar** untuk mendapatkan rekomendasi pekerjaan & konsultasi karir (*Career Advisor Agent*)"
            ),
            "agent_used": "GENERAL",
            "sql_query": None,
            "retrieved_jobs": []
        }
    ]

if "cv_text" not in st.session_state:
    st.session_state.cv_text = None

if "cv_filename" not in st.session_state:
    st.session_state.cv_filename = None

if "cv_analysis" not in st.session_state:
    st.session_state.cv_analysis = None

if "cv_matched_jobs" not in st.session_state:
    st.session_state.cv_matched_jobs = []


# ==========================================
# 2. SIDEBAR: API CONFIG, CV UPLOAD & PROMPTS
# ==========================================
with st.sidebar:
    st.title("⚙️ Backend & CV Setup")

    api_base_url = st.text_input(
        "FastAPI Backend URL",
        value="http://localhost:8080",
        help="Gunakan http://localhost:8080 saat testing di Cloud Shell, lalu ganti dengan URL GCP Cloud Run di Phase 4."
    ).rstrip("/")

    # Health check against GET /
    if st.button("🔌 Check API Status", use_container_width=True):
        try:
            res = requests.get(f"{api_base_url}/", timeout=5)
            if res.status_code == 200:
                st.success(f"Online: {res.json().get('service', 'Connected')}")
            else:
                st.warning(f"Status Code: {res.status_code}")
        except Exception as e:
            st.error(f"Offline / Unreachable: {e}")

    st.divider()

    # Advance Requirement: CV Upload calling POST /upload-cv
    st.subheader("📄 Upload CV (Advance Feature)")
    st.caption("Mendukung format **PDF, DOCX, atau TXT**.")
    uploaded_file = st.file_uploader(
        "Pilih file CV Anda",
        type=["pdf", "docx", "txt"],
        label_visibility="collapsed"
    )

    if uploaded_file is not None:
        # Only re-process if a new file is uploaded
        if st.session_state.cv_filename != uploaded_file.name:
            with st.spinner("Menganalisis CV & mencocokkan dengan Qdrant..."):
                try:
                    files = {
                        "file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)
                    }
                    res = requests.post(f"{api_base_url}/upload-cv", files=files, timeout=60)
                    if res.status_code == 200:
                        data = res.json()
                        st.session_state.cv_filename = data["filename"]
                        st.session_state.cv_text = data["cv_text"]
                        st.session_state.cv_analysis = data["initial_analysis"]
                        st.session_state.cv_matched_jobs = data["matched_jobs"]
                        st.success(f"✅ CV '{data['filename']}' aktif!")
                    else:
                        st.error(f"Error: {res.json().get('detail', res.text)}")
                except Exception as e:
                    st.error(f"Gagal upload CV: {e}")

    if st.session_state.cv_text:
        st.info(f"📎 **CV Aktif:** {st.session_state.cv_filename}\n\nMode **Career Advisor Agent** otomatis aktif di chat.")
        if st.button("🗑️ Hapus CV Aktif", use_container_width=True):
            st.session_state.cv_text = None
            st.session_state.cv_filename = None
            st.session_state.cv_analysis = None
            st.session_state.cv_matched_jobs = []
            st.rerun()

    st.divider()
    st.subheader("💡 Contoh Pertanyaan")
    example_prompts = [
        "Berapa total lowongan Remote dan Hybrid yang tersedia?",
        "Sebutkan lowongan kerja di Jakarta dengan gaji tertinggi.",
        "Cari lowongan yang membutuhkan skill Python dan SQL.",
        "Rekomendasikan pekerjaan dari CV saya dan skill apa yang perlu ditingkatkan?"
    ]
    for prompt in example_prompts:
        if st.button(prompt, use_container_width=True):
            st.session_state.pending_prompt = prompt


# ==========================================
# 3. HEADER & DATASET KPI METRICS (GET /stats)
# ==========================================
st.title("💼 Indonesian Job Market — Multi-Agent AI")
st.caption("Capstone Case 3 • LangGraph Supervisor (SQL + RAG + Career Advisor) • FastAPI • Qdrant & SQLite")

try:
    stats_res = requests.get(f"{api_base_url}/stats", timeout=3)
    if stats_res.status_code == 200:
        stats = stats_res.json()
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Lowongan", stats.get("total_jobs", 0))
        m2.metric("Lowongan Remote", stats.get("remote_jobs", 0))
        m3.metric("Lowongan Hybrid", stats.get("hybrid_jobs", 0))
        m4.metric("Info Gaji Tersedia", stats.get("jobs_with_salary", 0))
except Exception:
    st.warning("⚠️ Statistik database belum dapat dimuat. Pastikan backend FastAPI berjalan.")

st.divider()


# ==========================================
# 4. MAIN TABS: CHAT ASSISTANT & CV INSIGHTS
# ==========================================
tab_chat, tab_cv = st.tabs([
    "💬 Multi-Agent AI Chat (SQL, RAG & Career)",
    "🎯 Hasil Analisis CV & Rekomendasi Lowongan"
])

# --- TAB 1: CONVERSATIONAL MULTI-AGENT INTERFACE ---
with tab_chat:
    col_chat, col_inspector = st.columns([2.2, 1])

    with col_chat:
        chat_box = st.container(height=500)
        with chat_box:
            for msg in st.session_state.messages:
                with st.chat_message(msg["role"]):
                    if msg["role"] == "assistant" and msg.get("agent_used"):
                        badge_colors = {
                            "SQL": "🟦 SQL Agent (`jobs.db`)",
                            "RAG": "🟩 RAG Agent (`Qdrant`)",
                            "CAREER": "🟨 Career Advisor Agent (`CV + Qdrant`)",
                            "GENERAL": "⬜ General Assistant"
                        }
                        st.caption(badge_colors.get(msg["agent_used"], msg["agent_used"]))
                    st.markdown(msg["content"])

        # Handle either typed input or clicked sidebar example button
        typed_prompt = st.chat_input("Tanyakan lowongan, gaji, skill, atau konsultasi karir...")
        user_input = st.session_state.pop("pending_prompt", None) or typed_prompt

        if user_input:
            st.session_state.messages.append({"role": "user", "content": user_input})
            with chat_box:
                with st.chat_message("user"):
                    st.markdown(user_input)

            with chat_box:
                with st.chat_message("assistant"):
                    with st.spinner("Supervisor sedang memproses permintaan Anda..."):
                        try:
                            payload = {
                                "message": user_input,
                                "cv_context": st.session_state.cv_text
                            }
                            response = requests.post(f"{api_base_url}/chat", json=payload, timeout=120)
                            response.raise_for_status()
                            res_data = response.json()

                            answer = res_data["answer"]
                            agent_used = res_data["agent_used"]
                            sql_query = res_data.get("sql_query")
                            retrieved_jobs = res_data.get("retrieved_jobs", [])

                            badge_colors = {
                                "SQL": "🟦 SQL Agent (`jobs.db`)",
                                "RAG": "🟩 RAG Agent (`Qdrant`)",
                                "CAREER": "🟨 Career Advisor Agent (`CV + Qdrant`)",
                                "GENERAL": "⬜ General Assistant"
                            }
                            st.caption(badge_colors.get(agent_used, agent_used))
                            st.markdown(answer)

                            st.session_state.messages.append({
                                "role": "assistant",
                                "content": answer,
                                "agent_used": agent_used,
                                "sql_query": sql_query,
                                "retrieved_jobs": retrieved_jobs
                            })
                            st.rerun()
                        except Exception as e:
                            err_msg = f"❌ Gagal menghubungi `/chat`: {e}"
                            st.error(err_msg)

    # --- RIGHT COLUMN: LIVE AGENT EXECUTION INSPECTOR ---
    with col_inspector:
        st.subheader("🔍 Agent Execution Inspector")
        st.caption("Bukti teknis routing multi-agent, query SQL, dan hasil retrieval Qdrant.")

        assistant_msgs = [m for m in st.session_state.messages if m["role"] == "assistant"]
        if assistant_msgs:
            latest = assistant_msgs[-1]
            st.info(f"**Routed To:** `{latest.get('agent_used', 'N/A')}`")

            if latest.get("sql_query"):
                st.markdown("**Generated SQLite Query:**")
                st.code(latest["sql_query"], language="sql")

            if latest.get("retrieved_jobs"):
                st.markdown(f"**Top {len(latest['retrieved_jobs'])} Qdrant Vector Matches:**")
                for job in latest["retrieved_jobs"]:
                    with st.expander(f"[{job.get('score')}] {job.get('job_title')} - {job.get('company_name')}"):
                        st.markdown(f"**Lokasi:** {job.get('location')}")
                        st.markdown(f"**Tipe:** {job.get('work_type')} ({job.get('work_arrangement')})")
                        st.markdown(f"**Gaji:** {job.get('salary')}")
                        st.caption(job.get("text", "")[:400] + "...")

            if not latest.get("sql_query") and not latest.get("retrieved_jobs"):
                st.write("Tidak ada query SQL atau dokumen vektor yang dipanggil untuk pesan terakhir.")


# --- TAB 2: DEDICATED CV ANALYSIS & JOB RECOMMENDATIONS ---
with tab_cv:
    if not st.session_state.cv_text:
        st.info("👈 Silakan unggah file CV (**PDF, DOCX, atau TXT**) di sidebar sebelah kiri untuk melihat analisis profil otomatis dan top 5 rekomendasi pekerjaan yang cocok.")
    else:
        col_analysis, col_jobs = st.columns([1.2, 1])

        with col_analysis:
            st.subheader(f"📋 Analisis Profil & Saran Karir ({st.session_state.cv_filename})")
            with st.container(border=True):
                st.markdown(st.session_state.cv_analysis)

            with st.expander("📄 Lihat Teks CV yang Diekstrak"):
                st.text(st.session_state.cv_text)

        with col_jobs:
            st.subheader("🎯 Top 5 Rekomendasi Pekerjaan")
            for idx, job in enumerate(st.session_state.cv_matched_jobs, 1):
                with st.container(border=True):
                    st.markdown(f"**{idx}. {job.get('job_title')}** — *{job.get('company_name')}*")
                    st.caption(
                        f"📍 {job.get('location')} | 🏢 {job.get('work_arrangement')} | "
                        f"🕒 {job.get('work_type')} | 🎯 Match Score: **{job.get('score')}**"
                    )
                    st.markdown(f"💰 **Gaji:** `{job.get('salary')}`")
                    with st.expander("Detail Deskripsi Pekerjaan"):
                        st.write(job.get("text", ""))
