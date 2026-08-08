"""
agents/tools.py — Custom LangChain tools backing every module in the handbook:
Notes Agent, Task Agent, Knowledge Agent, Research Agent, Email Agent, Python Tool.
"""
import io
import os
import smtplib
import contextlib
from email.mime.text import MIMEText
from typing import Optional

from langchain_core.tools import tool
from langchain_community.tools import DuckDuckGoSearchRun, WikipediaQueryRun
from langchain_community.utilities import WikipediaAPIWrapper

import database as db
import knowledge_base as kb

# ---------------------------------------------------------------- Notes Agent
@tool
def save_note(title: str, content: str, category: str = "General") -> str:
    """Save a personal note with a title, content, and optional category
    (e.g. Meeting, Travel, Journal, Books, Work). Use this whenever the user
    asks to save/remember/note something down."""
    db.add_note(title, content, category)
    return f"Saved note '{title}' under category '{category}'."


@tool
def search_notes_tool(query: str) -> str:
    """Search the user's saved notes by keyword in the title or content."""
    results = db.search_notes(query)
    if not results:
        return "No matching notes found."
    return "\n".join(f"- [{r['category']}] {r['title']}: {r['content'][:150]}" for r in results[:8])


@tool
def list_all_notes(category: str = "All") -> str:
    """List the user's notes, optionally filtered by category."""
    notes = db.list_notes(category)
    if not notes:
        return "No notes found."
    return "\n".join(f"- (#{n['id']}) [{n['category']}] {n['title']}" for n in notes[:15])


# ---------------------------------------------------------------- Task Agent
@tool
def add_task(title: str, due_date: str = "") -> str:
    """Add a new task/to-do item for the user, with an optional due date (YYYY-MM-DD)."""
    db.add_task(title, due_date or None)
    return f"Added task: '{title}'" + (f" (due {due_date})" if due_date else "")


@tool
def list_pending_tasks() -> str:
    """List all pending (not yet completed) tasks."""
    tasks = db.list_tasks("pending")
    if not tasks:
        return "No pending tasks. All caught up!"
    return "\n".join(f"- (#{t['id']}) {t['title']}" + (f" [due {t['due_date']}]" if t["due_date"] else "") for t in tasks)


@tool
def mark_task_complete(task_id: int) -> str:
    """Mark a task as completed, given its numeric task id."""
    db.complete_task(task_id)
    return f"Marked task #{task_id} as completed."


@tool
def delete_task_tool(task_id: int) -> str:
    """Permanently delete a task, given its numeric task id."""
    db.delete_task(task_id)
    return f"Deleted task #{task_id}."


# ---------------------------------------------------------------- Knowledge Agent (RAG)
@tool
def search_knowledge_base_tool(query: str) -> str:
    """Search the user's uploaded documents (PDFs / notes / manuals) in the
    knowledge base to answer questions about their own uploaded content."""
    results = kb.search_knowledge_base(query, k=4)
    if not results:
        return "No relevant information found in the uploaded knowledge base. The user may not have uploaded relevant documents yet."
    formatted = []
    for r in results:
        formatted.append(f"[Source: {r['source']}]\n{r['content'][:600]}")
    return "\n\n".join(formatted)


# ---------------------------------------------------------------- Research Agent
_ddg = DuckDuckGoSearchRun()
_wiki = WikipediaQueryRun(api_wrapper=WikipediaAPIWrapper(top_k_results=2, doc_content_chars_max=1500))


@tool
def web_search(query: str) -> str:
    """Search the internet for current information — news, technology trends,
    competitor info, or anything requiring up-to-date external knowledge."""
    try:
        return _ddg.run(query)
    except Exception as e:
        return f"Web search failed: {e}"


@tool
def wikipedia_search(query: str) -> str:
    """Look up background / encyclopedic information on a topic via Wikipedia."""
    try:
        return _wiki.run(query)
    except Exception as e:
        return f"Wikipedia search failed: {e}"


# ---------------------------------------------------------------- Email Agent
@tool
def draft_email(to: str, subject: str, key_points: str) -> str:
    """Draft a professional email (does NOT send it) given a recipient, subject,
    and key points to cover. Returns the drafted email body for the user to review."""
    body = (
        f"Subject: {subject}\n\n"
        f"Hi,\n\n"
        f"{key_points}\n\n"
        f"Best regards"
    )
    return f"--- DRAFT EMAIL to {to} ---\n{body}"


@tool
def send_email(to: str, subject: str, body: str) -> str:
    """Send an email via SMTP. Requires EMAIL_ADDRESS and EMAIL_APP_PASSWORD to be
    configured in the .env file. Only use this after the user has confirmed the
    draft content and explicitly asked to send it."""
    address = os.getenv("EMAIL_ADDRESS")
    app_password = os.getenv("EMAIL_APP_PASSWORD")
    server = os.getenv("SMTP_SERVER", "smtp.gmail.com")
    port = int(os.getenv("SMTP_PORT", "587"))

    if not address or not app_password:
        return ("Email sending is not configured. Set EMAIL_ADDRESS and "
                "EMAIL_APP_PASSWORD in your .env file to enable sending. "
                "For now, here is the drafted email:\n\n" + body)
    try:
        msg = MIMEText(body)
        msg["Subject"] = subject
        msg["From"] = address
        msg["To"] = to
        with smtplib.SMTP(server, port) as s:
            s.starttls()
            s.login(address, app_password)
            s.sendmail(address, [to], msg.as_string())
        return f"Email sent to {to}."
    except Exception as e:
        return f"Failed to send email: {e}"


# ---------------------------------------------------------------- Python Tool
@tool
def run_python(code: str) -> str:
    """Execute Python code for calculations, data analysis, or generating summary
    tables (e.g. task completion stats). Only pandas/basic Python is available.
    Print the result you want returned; stdout is captured and returned."""
    allowed_globals = {"__builtins__": __builtins__, "db": db}
    try:
        import pandas as pd  # noqa
        allowed_globals["pd"] = pd
    except ImportError:
        pass
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(code, allowed_globals)
        output = buf.getvalue().strip()
        return output if output else "(code ran with no printed output)"
    except Exception as e:
        return f"Execution error: {e}"


ALL_TOOLS = [
    save_note, search_notes_tool, list_all_notes,
    add_task, list_pending_tasks, mark_task_complete, delete_task_tool,
    search_knowledge_base_tool,
    web_search, wikipedia_search,
    draft_email, send_email,
    run_python,
]
