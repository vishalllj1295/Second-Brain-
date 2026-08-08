"""
agents/coordinator.py
Module 1/8/9/10/12 — The Productivity Coordinator.

Uses a Groq-backed tool-calling agent as the router (equivalent in spirit to
RunnableBranch conditional routing: the LLM decides which tool/agent handles
each request, since Groq's tool-calling models do this natively and reliably).
Also implements the Structured Output "Daily Briefing" (Pydantic-validated)
by running several lookups in parallel (Module 9 - RunnableParallel) and then
asking the LLM to synthesize them into a fixed schema.
"""
import os
from typing import List
from pydantic import BaseModel, Field
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langchain_core.runnables import RunnableParallel, RunnableLambda

HAS_GROQ_KEY = bool(os.getenv("GROQ_API_KEY"))

import database as db
import knowledge_base as kb
from agents.tools import ALL_TOOLS, web_search

SYSTEM_PROMPT = """You are "Second Brain" — a personal AI knowledge & productivity assistant.
You help the user manage notes, tasks, their uploaded knowledge base, email drafts,
and quick research, and you generate daily briefings.

Rules:
- Use tools whenever the request needs real data (notes, tasks, documents, web info)
  rather than guessing.
- Be concise, warm, and organized. Use short bullet points where helpful.
- When asked to remember a preference about the user, store it by clearly stating
  it back so the app can persist it as long-term memory.
- Never fabricate note/task contents — always look them up with a tool first.
"""


def get_llm(temperature=0.3, model_name=None):
    api_key = os.getenv("GROQ_API_KEY")
    if not model_name:
        model_name = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env file.")
    return ChatGroq(model=model_name, api_key=api_key, temperature=temperature)


def build_agent(model_name=None):
    """Tool-calling agent executor (LangChain create_agent / bind_tools pattern)."""
    llm = get_llm(model_name=model_name)
    llm_with_tools = llm.bind_tools(ALL_TOOLS)
    tools_by_name = {t.name: t for t in ALL_TOOLS}
    return llm_with_tools, tools_by_name


def run_agent(user_input: str, chat_history: List[dict], memory_context: str = "") -> str:
    """Runs one turn of the tool-calling agent loop and returns the final text reply."""
    if not HAS_GROQ_KEY:
        return (
            "⚠️ AI features are disabled because GROQ_API_KEY is not set. "
            "Add it to your .env file and reload the app."
        )

    llm_with_tools, tools_by_name = build_agent()

    messages = [SystemMessage(content=SYSTEM_PROMPT)]
    if memory_context:
        messages.append(SystemMessage(content=f"Known long-term memory about the user:\n{memory_context}"))

    for m in chat_history[-12:]:
        if m["role"] == "user":
            messages.append(HumanMessage(content=m["content"]))
        else:
            messages.append(AIMessage(content=m["content"]))

    messages.append(HumanMessage(content=user_input))

    # Agentic tool-call loop (max 6 hops to stay snappy)
    for _ in range(6):
        try:
            response = llm_with_tools.invoke(messages)
        except Exception:
            # Fallback to ultra-reliable tool calling model if primary model tool syntax fails
            llm_fallback, tools_by_name = build_agent(model_name="llama-3.1-8b-instant")
            response = llm_fallback.invoke(messages)

        messages.append(response)
        if not getattr(response, "tool_calls", None):
            return response.content

        for call in response.tool_calls:
            tool_fn = tools_by_name.get(call["name"])
            if tool_fn is None:
                result = f"Unknown tool: {call['name']}"
            else:
                try:
                    result = tool_fn.invoke(call["args"])
                except Exception as e:
                    result = f"Tool error: {e}"
            from langchain_core.messages import ToolMessage
            messages.append(ToolMessage(content=str(result), tool_call_id=call["id"]))

    return "I ran into trouble completing that after several tool steps — could you rephrase or narrow the request?"


# ---------------------------------------------------------------- Module 12: Structured Output
class DailyBriefing(BaseModel):
    daily_summary: str = Field(description="2-3 sentence high-level overview of the day")
    important_emails: List[str] = Field(default_factory=list, description="Key email highlights, or note that email isn't connected")
    pending_tasks: List[str] = Field(default_factory=list, description="Pending task titles, most urgent first")
    knowledge_base_highlights: List[str] = Field(default_factory=list, description="Relevant snippets/topics from the user's uploaded documents")
    latest_research: List[str] = Field(default_factory=list, description="1-3 short bullet points of relevant current news/trends")
    recommendations: List[str] = Field(default_factory=list, description="2-3 actionable recommendations for today")
    next_actions: List[str] = Field(default_factory=list, description="Concrete next steps, ordered by priority")


def _fetch_tasks(_):
    return "\n".join(f"- {t['title']}" for t in db.list_tasks("pending")[:10]) or "No pending tasks."


def _fetch_notes(_):
    notes = db.list_notes()[:5]
    return "\n".join(f"- [{n['category']}] {n['title']}" for n in notes) or "No recent notes."


def _fetch_research(topic: str):
    try:
        return web_search.invoke(topic or "latest AI news today")
    except Exception as e:
        return f"(research unavailable: {e})"


def _fetch_kb_highlights(topic: str):
    results = kb.search_knowledge_base(topic or "project", k=3)
    if not results:
        return "No uploaded documents yet."
    return "\n".join(f"- ({r['source']}) {r['content'][:150]}" for r in results)


def generate_daily_briefing(research_topic: str = "AI news today") -> DailyBriefing:
    """Module 7/8/9: gathers tasks, notes, research, and KB highlights (in parallel),
    then asks the LLM to synthesize a schema-validated DailyBriefing (Module 12)."""
    if not HAS_GROQ_KEY:
        return DailyBriefing(
            daily_summary="AI briefing unavailable because GROQ_API_KEY is not configured.",
            important_emails=["Email not connected"],
            pending_tasks=[t[2:] for t in _fetch_tasks(None).splitlines()],
            knowledge_base_highlights=["Knowledge base search works without the LLM if documents are uploaded."],
            latest_research=["AI research is disabled until GROQ_API_KEY is set."],
            recommendations=["Add GROQ_API_KEY to your .env file and reload the app."],
            next_actions=["Configure your GROQ API key."]
        )

    parallel = RunnableParallel(
        tasks=RunnableLambda(_fetch_tasks),
        notes=RunnableLambda(_fetch_notes),
        research=RunnableLambda(_fetch_research),
        kb=RunnableLambda(_fetch_kb_highlights),
    )
    gathered = parallel.invoke(research_topic)

    prompt = f"""Build today's daily productivity briefing from this gathered data.

PENDING TASKS:
{gathered['tasks']}

RECENT NOTES:
{gathered['notes']}

WEB RESEARCH ({research_topic}):
{gathered['research']}

KNOWLEDGE BASE HIGHLIGHTS:
{gathered['kb']}

Note: no email inbox is connected in this demo, so leave important_emails as an empty
list or a single note saying email isn't connected, unless research/notes mention emails.
Fill every field of the schema thoughtfully based on the data above."""

    try:
        llm = get_llm(temperature=0.2)
        structured_llm = llm.with_structured_output(DailyBriefing)
        briefing = structured_llm.invoke(prompt)
    except Exception:
        fallback_llm = get_llm(temperature=0.2, model_name="llama-3.1-8b-instant")
        structured_llm = fallback_llm.with_structured_output(DailyBriefing)
        briefing = structured_llm.invoke(prompt)

    db.save_briefing(briefing.model_dump_json())
    return briefing

