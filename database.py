"""
database.py — Persistent storage layer (SQLite)
Handles: Notes, Tasks, Conversations (chat history), Long-Term Memory (user prefs)
"""
import sqlite3
import datetime
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(__file__).parent / "data" / "second_brain.db"
DB_PATH.parent.mkdir(exist_ok=True)


@contextmanager
def get_conn():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db():
    with get_conn() as conn:
        c = conn.cursor()
        c.execute("""CREATE TABLE IF NOT EXISTS notes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            category TEXT DEFAULT 'General',
            created_at TEXT
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS tasks (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            title TEXT NOT NULL,
            status TEXT DEFAULT 'pending',
            due_date TEXT,
            created_at TEXT,
            completed_at TEXT
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            session_id TEXT,
            role TEXT,
            content TEXT,
            created_at TEXT
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS memory (
            key TEXT PRIMARY KEY,
            value TEXT,
            updated_at TEXT
        )""")
        c.execute("""CREATE TABLE IF NOT EXISTS briefings (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            content TEXT,
            created_at TEXT
        )""")


# ---------------- Notes ----------------
def add_note(title, content, category="General"):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO notes (title, content, category, created_at) VALUES (?,?,?,?)",
            (title, content, category, datetime.datetime.now().isoformat()),
        )


def list_notes(category=None):
    with get_conn() as conn:
        if category and category != "All":
            rows = conn.execute(
                "SELECT * FROM notes WHERE category=? ORDER BY id DESC", (category,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM notes ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def search_notes(query):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM notes WHERE title LIKE ? OR content LIKE ? ORDER BY id DESC",
            (f"%{query}%", f"%{query}%"),
        ).fetchall()
        return [dict(r) for r in rows]


def delete_note(note_id):
    with get_conn() as conn:
        conn.execute("DELETE FROM notes WHERE id=?", (note_id,))


# ---------------- Tasks ----------------
def add_task(title, due_date=None):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO tasks (title, status, due_date, created_at) VALUES (?, 'pending', ?, ?)",
            (title, due_date, datetime.datetime.now().isoformat()),
        )


def list_tasks(status=None):
    with get_conn() as conn:
        if status:
            rows = conn.execute(
                "SELECT * FROM tasks WHERE status=? ORDER BY id DESC", (status,)
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM tasks ORDER BY id DESC").fetchall()
        return [dict(r) for r in rows]


def complete_task(task_id):
    with get_conn() as conn:
        conn.execute(
            "UPDATE tasks SET status='completed', completed_at=? WHERE id=?",
            (datetime.datetime.now().isoformat(), task_id),
        )


def delete_task(task_id):
    with get_conn() as conn:
        conn.execute("DELETE FROM tasks WHERE id=?", (task_id,))


# ---------------- Conversations ----------------
def save_message(session_id, role, content):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO conversations (session_id, role, content, created_at) VALUES (?,?,?,?)",
            (session_id, role, content, datetime.datetime.now().isoformat()),
        )


def get_history(session_id, limit=50):
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM conversations WHERE session_id=? ORDER BY id ASC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        return [dict(r) for r in rows]


def list_sessions():
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT DISTINCT session_id, MIN(created_at) as started FROM conversations GROUP BY session_id ORDER BY started DESC"
        ).fetchall()
        return [dict(r) for r in rows]


def clear_session(session_id):
    with get_conn() as conn:
        conn.execute("DELETE FROM conversations WHERE session_id=?", (session_id,))


# ---------------- Long-term memory ----------------
def set_memory(key, value):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO memory (key, value, updated_at) VALUES (?,?,?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value, updated_at=excluded.updated_at",
            (key, value, datetime.datetime.now().isoformat()),
        )


def get_memory(key, default=None):
    with get_conn() as conn:
        row = conn.execute("SELECT value FROM memory WHERE key=?", (key,)).fetchone()
        return row["value"] if row else default


def all_memory():
    with get_conn() as conn:
        rows = conn.execute("SELECT * FROM memory").fetchall()
        return {r["key"]: r["value"] for r in rows}


# ---------------- Briefings ----------------
def save_briefing(content):
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO briefings (content, created_at) VALUES (?,?)",
            (content, datetime.datetime.now().isoformat()),
        )


def latest_briefing():
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM briefings ORDER BY id DESC LIMIT 1"
        ).fetchone()
        return dict(row) if row else None
