"""
app.py — Second Brain: AI Personal Knowledge & Productivity Assistant
Streamlit UI. Run with: streamlit run app.py
"""
import os
import uuid
import tempfile
import datetime
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

import database as db
import knowledge_base as kb
from agents.coordinator import run_agent, generate_daily_briefing

# ============================================================== PAGE CONFIG
st.set_page_config(page_title="Second Brain", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")
db.init_db()

# ============================================================== THEME / CSS
st.markdown("""
<style>
:root {
    --bg-deep: #0b0c1a;
    --bg-panel: rgba(255,255,255,0.045);
    --border: rgba(255,255,255,0.09);
    --accent1: #8b7cf6;
    --accent2: #5b8def;
    --text-dim: #9aa0b4;
}
.stApp {
    background: radial-gradient(circle at 85% 8%, #2a2360 0%, transparent 45%),
                radial-gradient(circle at 10% 90%, #14204a 0%, transparent 50%),
                linear-gradient(180deg, #0b0c1a 0%, #0d0e20 100%);
    color: #eceefb;
}
section[data-testid="stSidebar"] {
    background: rgba(10,11,26,0.85);
    border-right: 1px solid var(--border);
}
h1, h2, h3 { color: #f2f3fb !important; letter-spacing: -0.01em; }
.hero-title { font-size: 2.1rem; font-weight: 700; margin-bottom: 0; }
.hero-sub { color: var(--text-dim); margin-top: 2px; }
.glass-card {
    background: var(--bg-panel);
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 18px 20px;
    margin-bottom: 14px;
    backdrop-filter: blur(6px);
}
.badge {
    display:inline-block; padding: 2px 10px; border-radius: 999px;
    font-size: 0.72rem; font-weight: 600; margin-right:6px;
    background: linear-gradient(90deg, var(--accent1), var(--accent2));
    color: white;
}
.pill {
    display:inline-block; padding: 3px 12px; border-radius: 999px;
    font-size: 0.75rem; background: rgba(255,255,255,0.08); color: var(--text-dim);
    margin-right: 6px; margin-bottom:6px; border: 1px solid var(--border);
}
.dot-active { color: #4ade80; font-size: 0.7rem; }
div[data-testid="stChatMessage"] { background: transparent; }
.stButton>button {
    border-radius: 10px; border: 1px solid var(--border);
    background: rgba(255,255,255,0.06); color: #eceefb;
}
.stButton>button:hover { border-color: var(--accent1); color: white; }
.stTextInput>div>div>input, .stTextArea textarea {
    background: rgba(255,255,255,0.05) !important; color: #eceefb !important;
    border-radius: 10px !important; border: 1px solid var(--border) !important;
}
[data-testid="stMetricValue"] { color: #f2f3fb; }
</style>
""", unsafe_allow_html=True)

# ============================================================== SESSION STATE
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8]
if "chat" not in st.session_state:
    st.session_state.chat = []
if "user_name" not in st.session_state:
    st.session_state.user_name = db.get_memory("user_name", "")

SESSION_ID = st.session_state.session_id

# ============================================================== SIDEBAR
with st.sidebar:
    st.markdown("### 🧠 Second Brain")
    st.caption("Your AI Knowledge & Productivity Assistant")
    if not GROQ_API_KEY:
        st.warning("GROQ_API_KEY is not set. Add it to your .env file to enable chat, daily briefing, and AI tool calls.")
    st.divider()

    # --- Upload Documents / Build Knowledge Base ---
    st.markdown("#### 📚 Knowledge Base")
    uploaded_files = st.file_uploader(
        "Upload PDFs or TXT files", type=["pdf", "txt"], accept_multiple_files=True
    )
    if st.button("Build / Update Knowledge Base", use_container_width=True):
        if not uploaded_files:
            st.warning("Upload at least one file first.")
        else:
            total_chunks = 0
            with st.spinner("Indexing documents..."):
                for f in uploaded_files:
                    suffix = os.path.splitext(f.name)[1]
                    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
                        tmp.write(f.getbuffer())
                        tmp_path = tmp.name
                    total_chunks += kb.ingest_file(tmp_path, f.name)
                    os.unlink(tmp_path)
            st.success(f"Indexed {total_chunks} chunks from {len(uploaded_files)} file(s).")

    sources = kb.list_kb_sources()
    if sources:
        st.caption(f"{kb.kb_document_count()} chunks indexed")
        for s in sources:
            st.markdown(f"<span class='pill'>📄 {s}</span>", unsafe_allow_html=True)

    st.divider()

    # --- Notes ---
    st.markdown("#### 🗒️ Notes")
    with st.expander("➕ Add a note"):
        n_title = st.text_input("Title", key="note_title")
        n_cat = st.selectbox("Category", ["General", "Meeting", "Travel", "Journal", "Books", "Work", "Ideas"], key="note_cat")
        n_content = st.text_area("Content", key="note_content", height=80)
        if st.button("Save note", key="save_note_btn"):
            if n_title and n_content:
                db.add_note(n_title, n_content, n_cat)
                st.success("Note saved.")
                st.rerun()
            else:
                st.warning("Add a title and content.")

    notes = db.list_notes()
    with st.expander(f"📋 View notes ({len(notes)})"):
        for n in notes[:20]:
            c1, c2 = st.columns([5, 1])
            c1.markdown(f"**{n['title']}** · <span class='pill'>{n['category']}</span>", unsafe_allow_html=True)
            if c2.button("🗑️", key=f"del_note_{n['id']}"):
                db.delete_note(n["id"])
                st.rerun()

    st.divider()

    # --- Tasks ---
    st.markdown("#### ✅ Tasks")
    with st.form("add_task_form", clear_on_submit=True):
        t_title = st.text_input("New task")
        t_due = st.date_input("Due date", value=None)
        submitted = st.form_submit_button("Add task")
        if submitted and t_title:
            db.add_task(t_title, str(t_due) if t_due else None)
            st.rerun()

    pending = db.list_tasks("pending")
    with st.expander(f"📌 Pending tasks ({len(pending)})", expanded=True):
        for t in pending[:15]:
            c1, c2, c3 = st.columns([5, 1, 1])
            due = f" · due {t['due_date']}" if t["due_date"] else ""
            c1.markdown(f"{t['title']}{due}")
            if c2.button("✔️", key=f"done_{t['id']}"):
                db.complete_task(t["id"])
                st.rerun()
            if c3.button("🗑️", key=f"deltask_{t['id']}"):
                db.delete_task(t["id"])
                st.rerun()

    st.divider()

    # --- Previous Conversations ---
    st.markdown("#### 💬 Previous Conversations")
    sessions = db.list_sessions()
    for s in sessions[:8]:
        label = f"{s['session_id']} · {s['started'][:16]}"
        if st.button(label, key=f"sess_{s['session_id']}", use_container_width=True):
            st.session_state.session_id = s["session_id"]
            hist = db.get_history(s["session_id"])
            st.session_state.chat = [{"role": h["role"], "content": h["content"]} for h in hist]
            st.rerun()

    if st.button("🧹 Clear current chat", use_container_width=True):
        db.clear_session(SESSION_ID)
        st.session_state.chat = []
        st.rerun()

# ============================================================== HEADER
hour = datetime.datetime.now().hour
greeting = "Good morning" if hour < 12 else ("Good afternoon" if hour < 18 else "Good evening")
name_part = f", {st.session_state.user_name}" if st.session_state.user_name else ""

head_l, head_r = st.columns([3, 1])
with head_l:
    st.markdown(f"<div class='hero-title'>{greeting}{name_part} ✨</div>", unsafe_allow_html=True)
    st.markdown("<div class='hero-sub'>Your AI assistant is ready to help you focus on what matters most.</div>", unsafe_allow_html=True)
with head_r:
    pending_n = len(db.list_tasks("pending"))
    completed_n = len(db.list_tasks("completed"))
    total_n = pending_n + completed_n
    focus_score = int((completed_n / total_n) * 100) if total_n else 0
    st.markdown(f"""
    <div class='glass-card' style='text-align:center;'>
        <div style='color:var(--text-dim); font-size:0.8rem;'>Focus Score</div>
        <div style='font-size:2rem; font-weight:700; background:linear-gradient(90deg,var(--accent1),var(--accent2));
                     -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>{focus_score}%</div>
        <div style='color:var(--text-dim); font-size:0.72rem;'>{completed_n}/{total_n or 0} tasks done</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("")

tab_chat, tab_briefing, tab_research, tab_kb, tab_stats = st.tabs(
    ["💬 Chat", "📰 Daily Briefing", "🔎 Research", "📖 Knowledge Search", "📊 Productivity Stats"]
)

# ============================================================== CHAT TAB
with tab_chat:
    col_main, col_side = st.columns([3, 1])

    with col_side:
        st.markdown("<div class='glass-card'><b>⚡ Quick Actions</b></div>", unsafe_allow_html=True)
        quick_prompts = {
            "📰 Prepare my daily briefing": "Prepare today's briefing.",
            "🗒️ Show all my notes": "Show all my notes.",
            "✅ What's pending today?": "Show today's pending tasks.",
            "🔎 Latest AI news": "Research the latest AI news.",
            "📄 Search my documents": "Search my uploaded documents for key highlights.",
        }
        for label, prompt in quick_prompts.items():
            if st.button(label, use_container_width=True, key=f"qp_{label}"):
                st.session_state["_pending_prompt"] = prompt

        st.markdown("<div class='glass-card'><b>🎯 Today's Focus</b></div>", unsafe_allow_html=True)
        for t in db.list_tasks("pending")[:5]:
            st.markdown(f"☐ {t['title']}")
        if not db.list_tasks("pending"):
            st.caption("Nothing pending — nice!")

    with col_main:
        for msg in st.session_state.chat:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        prompt = st.chat_input("Ask your Second Brain anything…")
        if "_pending_prompt" in st.session_state:
            prompt = st.session_state.pop("_pending_prompt")

        if prompt:
            st.session_state.chat.append({"role": "user", "content": prompt})
            db.save_message(SESSION_ID, "user", prompt)
            with st.chat_message("user"):
                st.markdown(prompt)

            # crude long-term memory capture: "remember that..." / "my name is..."
            lowered = prompt.lower()
            if "my name is" in lowered:
                name = prompt.split("my name is", 1)[1].strip().split(".")[0].split(",")[0]
                if name:
                    db.set_memory("user_name", name.title())
                    st.session_state.user_name = name.title()
            if lowered.startswith("remember that") or "remember that" in lowered:
                db.set_memory(f"pref_{uuid.uuid4().hex[:6]}", prompt)

            memory_ctx = "\n".join(f"- {v}" for v in db.all_memory().values())

            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    if not GROQ_API_KEY:
                        reply = (
                            "⚠️ AI features are disabled because GROQ_API_KEY is not set. "
                            "Add it to your .env file and reload the app."
                        )
                    else:
                        try:
                            reply = run_agent(prompt, st.session_state.chat[:-1], memory_ctx)
                        except Exception as e:
                            reply = (f"⚠️ Error: {e}\n\n"
                                     "Make sure GROQ_API_KEY is set in your .env file.")
                st.markdown(reply)

            st.session_state.chat.append({"role": "assistant", "content": reply})
            db.save_message(SESSION_ID, "assistant", reply)

# ============================================================== DAILY BRIEFING TAB
with tab_briefing:
    st.markdown("#### 📰 Daily Briefing Generator")
    topic = st.text_input("Research focus for today's briefing", value="AI news today")
    if st.button("✨ Generate Today's Briefing", type="primary"):
        if not GROQ_API_KEY:
            st.error("Cannot generate briefing because GROQ_API_KEY is not set. Add it to your .env file.")
        else:
            with st.spinner("Gathering tasks, notes, research and knowledge base highlights..."):
                try:
                    briefing = generate_daily_briefing(topic)
                    st.session_state["last_briefing"] = briefing
                except Exception as e:
                    st.error(f"Could not generate briefing: {e}")

    briefing = st.session_state.get("last_briefing")
    if briefing:
        st.markdown(f"<div class='glass-card'><b>Summary</b><br>{briefing.daily_summary}</div>", unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("<div class='glass-card'><b>✅ Pending Tasks</b><br>" +
                        "".join(f"• {t}<br>" for t in briefing.pending_tasks or ["None"]) + "</div>", unsafe_allow_html=True)
            st.markdown("<div class='glass-card'><b>📧 Important Emails</b><br>" +
                        "".join(f"• {e}<br>" for e in briefing.important_emails or ["Email not connected"]) + "</div>", unsafe_allow_html=True)
            st.markdown("<div class='glass-card'><b>📖 Knowledge Base Highlights</b><br>" +
                        "".join(f"• {k}<br>" for k in briefing.knowledge_base_highlights or ["None"]) + "</div>", unsafe_allow_html=True)
        with c2:
            st.markdown("<div class='glass-card'><b>🔎 Latest Research</b><br>" +
                        "".join(f"• {r}<br>" for r in briefing.latest_research or ["None"]) + "</div>", unsafe_allow_html=True)
            st.markdown("<div class='glass-card'><b>💡 Recommendations</b><br>" +
                        "".join(f"• {r}<br>" for r in briefing.recommendations or ["None"]) + "</div>", unsafe_allow_html=True)
            st.markdown("<div class='glass-card'><b>➡️ Next Actions</b><br>" +
                        "".join(f"• {a}<br>" for a in briefing.next_actions or ["None"]) + "</div>", unsafe_allow_html=True)

        # Downloads
        txt_report = (
            f"DAILY BRIEFING — {datetime.date.today()}\n\n"
            f"SUMMARY:\n{briefing.daily_summary}\n\n"
            f"PENDING TASKS:\n" + "\n".join(f"- {t}" for t in briefing.pending_tasks) + "\n\n"
            f"IMPORTANT EMAILS:\n" + "\n".join(f"- {e}" for e in briefing.important_emails) + "\n\n"
            f"KNOWLEDGE BASE HIGHLIGHTS:\n" + "\n".join(f"- {k}" for k in briefing.knowledge_base_highlights) + "\n\n"
            f"LATEST RESEARCH:\n" + "\n".join(f"- {r}" for r in briefing.latest_research) + "\n\n"
            f"RECOMMENDATIONS:\n" + "\n".join(f"- {r}" for r in briefing.recommendations) + "\n\n"
            f"NEXT ACTIONS:\n" + "\n".join(f"- {a}" for a in briefing.next_actions)
        )
        dcol1, dcol2 = st.columns(2)
        dcol1.download_button("⬇️ Download as TXT", txt_report, file_name="daily_briefing.txt")

        try:
            from fpdf import FPDF
            pdf = FPDF()
            pdf.add_page()
            pdf.set_font("Helvetica", size=11)
            for line in txt_report.split("\n"):
                pdf.multi_cell(0, 6, line.encode("latin-1", "replace").decode("latin-1"))
            pdf_bytes = bytes(pdf.output(dest="S"))
            dcol2.download_button("⬇️ Download as PDF", pdf_bytes, file_name="daily_briefing.pdf", mime="application/pdf")
        except Exception:
            pass
    else:
        st.info("Click **Generate Today's Briefing** to combine your tasks, notes, research and knowledge base into one structured report.")

# ============================================================== RESEARCH TAB
with tab_research:
    st.markdown("#### 🔎 Research Agent")
    st.caption("Internet search + Wikipedia — AI news, tech trends, competitor info, industry updates.")
    rq = st.text_input("Research a topic", placeholder="e.g. latest developments in agentic AI")
    if st.button("Research", type="primary") and rq:
        from agents.tools import web_search, wikipedia_search
        with st.spinner("Researching..."):
            web_result = web_search.invoke(rq)
            wiki_result = wikipedia_search.invoke(rq)
        st.markdown(f"<div class='glass-card'><b>🌐 Web Search</b><br>{web_result}</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='glass-card'><b>📚 Wikipedia</b><br>{wiki_result}</div>", unsafe_allow_html=True)

# ============================================================== KNOWLEDGE SEARCH TAB
with tab_kb:
    st.markdown("#### 📖 Search Your Uploaded Knowledge Base")
    kq = st.text_input("Ask something about your uploaded documents", key="kb_query")
    if st.button("Search Knowledge Base", type="primary") and kq:
        results = kb.search_knowledge_base(kq, k=5)
        if not results:
            st.warning("No results — upload documents in the sidebar first.")
        for r in results:
            st.markdown(f"<div class='glass-card'><span class='badge'>{r['source']}</span><br>{r['content']}</div>", unsafe_allow_html=True)

# ============================================================== STATS TAB
with tab_stats:
    st.markdown("#### 📊 Productivity Stats")
    all_tasks = db.list_tasks()
    if not all_tasks:
        st.info("No tasks yet — add some in the sidebar to see stats here.")
    else:
        import pandas as pd
        df = pd.DataFrame(all_tasks)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total tasks", len(df))
        c2.metric("Completed", int((df["status"] == "completed").sum()))
        c3.metric("Pending", int((df["status"] == "pending").sum()))
        st.bar_chart(df["status"].value_counts())
        st.dataframe(df[["title", "status", "due_date", "created_at"]], use_container_width=True)
