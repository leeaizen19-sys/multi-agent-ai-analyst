"""
F7 — Supervisor / Router.
The manager agent: reads the question + what's been collected so far,
and decides which specialist runs next, or that the answer is ready.

Test alone:
    python -m agents.supervisor "how many customers churned last quarter?"
"""
import sys
from typing import Literal

from pydantic import BaseModel, Field

from config import llm
from state import AgentState


class Route(BaseModel):
    next: Literal["retriever", "web", "data", "code", "finish"] = Field(
        description="Which specialist should run next, or 'finish' if the "
        "question is already fully answered by what's been collected."
    )
    reason: str = Field(description="One short sentence explaining the choice.")


_router_llm = llm.with_structured_output(Route)


def supervisor(state: AgentState) -> dict:
    collected = state.get("steps", [])
    have_docs = bool(state.get("documents"))
    have_sql = bool(state.get("sql_result"))
    have_code = bool(state.get("code_result"))

    prompt = (
        f"Question: {state['question']}\n"
        f"Agents already run: {collected}\n"
        f"Have document evidence: {have_docs}\n"
        f"Have SQL result: {have_sql}\n"
        f"Have code result: {have_code}\n\n"
        "Route to exactly one specialist that would help most next:\n"
        "- retriever: for questions answerable from internal documents/notes\n"
        "- web: for questions needing current/external information\n"
        "- data: for questions needing a database count/aggregate ('how many...', 'average...')\n"
        "- code: for questions needing a calculation on numbers you already have\n"
        "- finish: once enough evidence is collected to answer fully\n"
        "Avoid re-running an agent that already ran unless clearly necessary."
    )
    decision = _router_llm.invoke(prompt)
    return {
        "plan": decision.next,
        "steps": state["steps"] + [f"supervisor→{decision.next}"],
    }


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "How many customers churned last quarter?"
    print(supervisor({"question": q, "steps": [], "documents": [], "revisions": 0}))
