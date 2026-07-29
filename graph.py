"""
F9 — Supervisor graph (wiring).
Connects: memory recall -> supervisor -> specialist -> back to supervisor
-> (finish) -> generate -> critic -> finish or revise (back to supervisor).

A recursion_limit on invoke() guarantees the graph always terminates even
if routing misbehaves.

Run end-to-end:
    python graph.py "How many customers churned in Q1-2026, and why?"
"""
import sys

from langgraph.graph import StateGraph, END

from state import AgentState
from memory import recall_relevant, remember_turn
from agents.retriever import retriever_agent
from agents.web import web_agent
from agents.data_sql import data_agent
from agents.code_agent import code_agent
from agents.supervisor import supervisor
from agents.critic import generate_answer, critic, route_after_critic


def recall_node(state: AgentState) -> dict:
    """F10 — pull relevant history before the supervisor plans."""
    history = recall_relevant(state["question"])
    return {"history": history, "steps": state["steps"] + ["memory"]}


def build_graph():
    g = StateGraph(AgentState)

    g.add_node("memory", recall_node)
    g.add_node("supervisor", supervisor)
    g.add_node("retriever", retriever_agent)
    g.add_node("web", web_agent)
    g.add_node("data", data_agent)
    g.add_node("code", code_agent)
    g.add_node("generate", generate_answer)
    g.add_node("critic", critic)

    g.set_entry_point("memory")
    g.add_edge("memory", "supervisor")

    g.add_conditional_edges(
        "supervisor",
        lambda s: s["plan"],
        {
            "retriever": "retriever",
            "web": "web",
            "data": "data",
            "code": "code",
            "finish": "generate",
        },
    )
    for a in ["retriever", "web", "data", "code"]:
        g.add_edge(a, "supervisor")

    g.add_edge("generate", "critic")
    g.add_conditional_edges(
        "critic", route_after_critic, {"finish": END, "revise": "supervisor"}
    )

    return g.compile()


app = build_graph()


def ask(question: str, trace_callbacks=None) -> AgentState:
    initial: AgentState = {
        "question": question,
        "plan": "",
        "documents": [],
        "sql_result": None,
        "code_result": None,
        "answer": "",
        "steps": [],
        "revisions": 0,
        "history": [],
    }
    config = {"recursion_limit": 25}
    if trace_callbacks:
        config["callbacks"] = trace_callbacks

    final_state = app.invoke(initial, config=config)
    remember_turn(question, final_state["answer"])
    return final_state


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "How many customers churned in Q1-2026, and why?"
    result = ask(q)
    print("\n=== TRACE ===")
    for step in result["steps"]:
        print(" ->", step)
    print("\n=== ANSWER ===")
    print(result["answer"])
