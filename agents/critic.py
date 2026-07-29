"""
F8 — Critic / Verifier (+ the "generate" node that drafts the answer).

generate_answer: once the supervisor says 'finish', draft an answer from
whatever evidence was collected.

critic: checks the drafted answer against the gathered evidence. Approves
it, or sends it back to the supervisor to revise (bumping `revisions`).

Test alone:
    python -m agents.critic
"""
from pydantic import BaseModel, Field

from config import llm, get_text
from state import AgentState

MAX_REVISIONS = 2  # combined with the graph's recursion limit, guarantees termination


def _evidence_blob(state: AgentState) -> str:
    parts = []
    if state.get("documents"):
        parts.append("Documents:\n" + "\n---\n".join(state["documents"]))
    if state.get("sql_result"):
        parts.append("SQL result:\n" + state["sql_result"])
    if state.get("code_result"):
        parts.append("Code result:\n" + state["code_result"])
    return "\n\n".join(parts) if parts else "(no evidence collected)"


def generate_answer(state: AgentState) -> dict:
    prompt = (
        f"Question: {state['question']}\n\nEvidence:\n{_evidence_blob(state)}\n\n"
        "Write a concise, direct answer using ONLY the evidence above. "
        "If the evidence doesn't support a confident answer, say so explicitly."
    )
    answer = get_text(llm.invoke(prompt)).strip()
    return {"answer": answer, "steps": state["steps"] + ["generate"]}


class Verdict(BaseModel):
    ok: bool = Field(description="True if the answer is correct AND fully supported by the evidence.")
    reason: str = Field(description="One short sentence justifying the verdict.")


_critic_llm = llm.with_structured_output(Verdict)


def critic(state: AgentState) -> dict:
    prompt = (
        f"Question: {state['question']}\n\nEvidence:\n{_evidence_blob(state)}\n\n"
        f"Drafted answer: {state['answer']}\n\n"
        "Is this answer correct AND fully supported by the evidence above? "
        "Reject it if it states something the evidence doesn't back up."
    )
    verdict = _critic_llm.invoke(prompt)
    return {
        "revisions": state["revisions"] + (0 if verdict.ok else 1),
        "steps": state["steps"] + [f"critic({'ok' if verdict.ok else 'revise: ' + verdict.reason})"],
    }


def route_after_critic(state: AgentState) -> str:
    """finish if approved, or revisions exhausted (safety valve); else revise."""
    last_step = state["steps"][-1] if state["steps"] else ""
    approved = last_step.startswith("critic(ok")
    if approved or state["revisions"] >= MAX_REVISIONS:
        return "finish"
    return "revise"


if __name__ == "__main__":
    demo_state: AgentState = {
        "question": "How many customers churned in Q1-2026?",
        "documents": [],
        "sql_result": "SQL: SELECT COUNT(*) FROM customers WHERE churned=1 AND quarter='Q1-2026'\nResult: [(51,)]",
        "code_result": None,
        "answer": "",
        "steps": [],
        "revisions": 0,
    }
    demo_state.update(generate_answer(demo_state))
    print("Answer:", demo_state["answer"])
    demo_state.update(critic(demo_state))
    print("Steps:", demo_state["steps"])
