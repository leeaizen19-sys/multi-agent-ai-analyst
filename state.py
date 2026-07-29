"""
F1 — Shared state.
One AgentState flows through every node of the graph. Every agent reads
some of it and returns a partial update (LangGraph merges dict updates
into the running state automatically).
"""
from typing import TypedDict, List, Optional


class AgentState(TypedDict):
    question: str                    # the user's original question
    plan: str                        # supervisor's routing decision
    documents: List[str]             # chunks collected by retriever/web
    sql_result: Optional[str]        # output of the data (SQL) agent
    code_result: Optional[str]       # output of the code agent
    answer: str                      # the drafted / final answer
    steps: List[str]                 # trace of every node visited, in order
    revisions: int                   # how many times the critic sent it back
    history: List[str]               # relevant past turns pulled from memory (F10)
