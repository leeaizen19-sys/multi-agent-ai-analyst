"""
F3 — Retriever agent.
The RAG agent: retrieves the top-k relevant chunks for the question from
the Qdrant vector store built in F2.

Test alone:
    python -m agents.retriever "why are customers churning?"
"""
import sys

from ingestion import build_vectorstore
from state import AgentState

_vectorstore = None


def _get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = build_vectorstore()
    return _vectorstore


def retriever_agent(state: AgentState) -> dict:
    docs = _get_vectorstore().as_retriever(search_kwargs={"k": 4}).invoke(
        state["question"]
    )
    return {
        "documents": state.get("documents", []) + [d.page_content for d in docs],
        "steps": state["steps"] + ["retriever"],
    }


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "Why are customers cancelling?"
    result = retriever_agent(
        {"question": q, "documents": [], "steps": [], "revisions": 0}
    )
    for i, doc in enumerate(result["documents"], 1):
        print(f"--- chunk {i} ---\n{doc}\n")
