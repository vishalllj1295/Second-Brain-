# 🧠 Second Brain — AI Personal Knowledge & Productivity Assistant

A LangChain + Streamlit "second brain" that combines memory, document retrieval (RAG),
internet research, notes, task management, and daily briefings into one AI assistant —
powered by **Groq** (fast, free-tier LLM inference).

Built to satisfy the *AI Personal Knowledge & Productivity Assistant* capstone brief:
Notes Agent, Task Agent, Knowledge Agent (RAG), Research Agent, Email Agent,
Daily Briefing Generator (structured output via Pydantic), short/long-term memory
(SQLite), and a ChromaDB knowledge base.

---

## 1. Requirements

- Python 3.10–3.12
- A free Groq API key → https://console.groq.com/keys

> ⚠️ **Security note:** never hardcode your API key in source files or share it in
> chat/screenshots. Put it only in your local `.env` file (which is git-ignored).
> If you've ever pasted a real key anywhere public, regenerate it immediately.

## 2. Setup

```bash
# 1. Unzip / clone the project, then enter the folder
cd second_brain

# 2. Create a virtual environment
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Configure your API key
cp .env.example .env
# then open .env and set:
#   GROQ_API_KEY=gsk_your_own_key_here
```

## 3. Run

```bash
streamlit run app.py
```

This opens the app at `http://localhost:8501`.

First run will download the local embedding model
(`sentence-transformers/all-MiniLM-L6-v2`, ~90MB) used for the knowledge base —
this is free and runs locally, so document search doesn't use your Groq quota.

## 4. Using the app

| Sidebar section | What it does |
|---|---|
| **Knowledge Base** | Upload PDFs/TXT files → click "Build / Update Knowledge Base" to index them into ChromaDB |
| **Notes** | Add/browse/delete personal notes by category |
| **Tasks** | Add tasks with due dates, mark complete, delete |
| **Previous Conversations** | Switch between saved chat sessions (stored in SQLite) |

| Main tabs | What it does |
|---|---|
| **💬 Chat** | Talk to the agent — it automatically decides which tool/agent to call (notes, tasks, KB search, web search, email drafting, Python analysis) |
| **📰 Daily Briefing** | Generates a schema-validated report combining tasks, notes, research and KB highlights; download as TXT or PDF |
| **🔎 Research** | Direct web + Wikipedia search, outside of chat |
| **📖 Knowledge Search** | Direct semantic search over your uploaded documents |
| **📊 Productivity Stats** | Task completion charts (also available to the agent via the Python tool) |

### Example things to try in Chat
- "My name is Alex. Remember that I prefer concise reports."
- "Save a note about tomorrow's client presentation."
- "Add a task to prepare the workshop slides, due Friday."
- "Show today's pending tasks."
- "Research the latest AI news."
- "Search my uploaded documents for the architecture discussed in Project Alpha."
- "Draft a follow-up email to sarah@example.com about yesterday's client meeting."
- "Prepare today's briefing."

### Optional: enable real email sending
By default, `draft_email` only drafts text (nothing is sent). To let the
`send_email` tool actually send mail, set in `.env`:
```
EMAIL_ADDRESS=you@gmail.com
EMAIL_APP_PASSWORD=your_16_char_app_password   # https://myaccount.google.com/apppasswords
```

## 5. Project structure

```
second_brain/
├── app.py                  # Streamlit UI (dark dashboard theme)
├── database.py              # SQLite: notes, tasks, conversations, long-term memory
├── knowledge_base.py         # ChromaDB RAG ingestion + retrieval
├── agents/
│   ├── tools.py              # All LangChain @tool definitions (Modules 2–7, 13)
│   └── coordinator.py        # Tool-calling router agent + structured Daily Briefing (Modules 1,8–12)
├── data/                     # SQLite DB file lives here (auto-created)
├── chroma_db/                # Persisted vector store (auto-created)
├── requirements.txt
├── .env.example
└── README.md
```

## 6. How each capstone module maps to the code

| Module | Implementation |
|---|---|
| 1. AI Productivity Chat | `app.py` chat tab + `coordinator.run_agent` |
| 2. Knowledge Base Agent (RAG) | `knowledge_base.py` + `search_knowledge_base_tool` |
| 3. Research Agent | `web_search` (DuckDuckGo) + `wikipedia_search` in `agents/tools.py` |
| 4. Email Agent | `draft_email` / `send_email` in `agents/tools.py` |
| 5. Notes Agent | `save_note` / `search_notes_tool` / `list_all_notes` + sidebar UI |
| 6. Task Management Agent | `add_task` / `list_pending_tasks` / `mark_task_complete` / `delete_task_tool` |
| 7. Daily Briefing Generator | `coordinator.generate_daily_briefing` |
| 8. Sequential Workflow | The `run_agent` tool-call loop (collect → search → research → summarize → store) |
| 9. Parallel Processing | `RunnableParallel` in `generate_daily_briefing` (tasks/notes/research/KB fetched concurrently) |
| 10. Conditional Routing | Groq tool-calling model chooses the right tool per request (functionally equivalent to `RunnableBranch`, and more robust for free-form input) |
| 11. Memory | `database.py` — `conversations` table (short-term/session) + `memory` table (long-term) |
| 12. Structured Output | `DailyBriefing(BaseModel)` + `with_structured_output` |
| 13. Python Tool | `run_python` tool in `agents/tools.py`, plus the Stats tab |
| 14. Google Drive (optional) | Not implemented in this build — see "Extending" below |

## 7. Extra features added beyond the base spec
- **Focus Score** widget (task completion %) on the dashboard header
- **Quick Actions** panel in chat for one-click common requests
- **Productivity Stats** tab with charts over your task history
- **PDF export** of the daily briefing (in addition to TXT)
- **Session switcher** to revisit any previous conversation
- **Long-term memory capture** — mention "remember that…" or "my name is…" and the assistant persists it and reuses it in future chats

## 8. Extending
- **Google Drive integration**: add a `google_drive.py` using `google-api-python-client`
  + OAuth, then register new `@tool`s (`upload_to_drive`, `search_drive`) in `agents/tools.py`.
- **Swap the LLM**: change `GROQ_MODEL` in `.env` to any Groq-hosted tool-calling model
  (e.g. `llama-3.1-8b-instant` for speed, `llama-3.3-70b-versatile` for quality).
- **Swap vector DB**: `knowledge_base.py` is isolated — swap in Pinecone/Weaviate by
  changing only that file.

## 9. Troubleshooting
- **"GROQ_API_KEY is not set"** → make sure `.env` exists (copied from `.env.example`) and is in the same folder as `app.py`.
- **Knowledge base returns nothing** → click "Build / Update Knowledge Base" after uploading files; ingestion isn't automatic.
- **Slow first run** → the embedding model download only happens once.
- **Email tool says "not configured"** → expected unless you set `EMAIL_ADDRESS` / `EMAIL_APP_PASSWORD`.
