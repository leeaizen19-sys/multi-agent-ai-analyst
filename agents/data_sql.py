"""
F5 — Data agent (text-to-SQL).
Writes a SQL query from the plain-text question, runs it read-only on
data/company.db, and returns the query + result.

Test alone:
    python -m agents.data_sql "how many customers churned last quarter?"
"""
import os
import sys

from langchain_community.utilities import SQLDatabase

from config import llm, get_text
from state import AgentState

DB_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "company.db")
_db = None

FORBIDDEN = ("insert", "update", "delete", "drop", "alter", "create", "attach", "pragma")


def _get_db() -> SQLDatabase:
    global _db
    if _db is None:
        if not os.path.exists(DB_PATH):
            raise RuntimeError(
                f"{DB_PATH} not found — run `python db/init_db.py` first."
            )
        _db = SQLDatabase.from_uri(f"sqlite:///{DB_PATH}")
    return _db


def _is_safe_select(sql: str) -> bool:
    lowered = sql.strip().lower()
    if not lowered.startswith("select"):
        return False
    return not any(word in lowered for word in FORBIDDEN)


def data_agent(state: AgentState) -> dict:
    db = _get_db()
    prompt = (
        f"You write SQLite queries.\nSchema:\n{db.get_table_info()}\n\n"
        f"Write ONE read-only SELECT query (no explanation, SQL only, no "
        f"markdown fences) that answers: {state['question']}"
    )
    raw = get_text(llm.invoke(prompt)).strip()
    sql = raw.strip("`").replace("sql\n", "").strip()

    assert _is_safe_select(sql), f"Rejected unsafe/non-SELECT query: {sql}"

    result = db.run(sql)
    return {
        "sql_result": f"SQL: {sql}\nResult: {result}",
        "steps": state["steps"] + ["data(sql)"],
    }


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "How many customers churned in Q1-2026?"
    print(data_agent({"question": q, "steps": [], "revisions": 0})["sql_result"])
