"""
F4 — Web agent.
Tavily web search for questions outside the local documents. Skips
gracefully (returns state unchanged) if no TAVILY_API_KEY is set, so the
graph still runs without this optional key.

Test alone:
    python -m agents.web "latest fintech churn benchmarks 2026"
"""
import sys

from config import TAVILY_API_KEY
from state import AgentState


def web_agent(state: AgentState) -> dict:
    if not TAVILY_API_KEY:
        # Optional key missing — skip gracefully, don't break the graph.
        return {"steps": state["steps"] + ["web(skipped-no-key)"]}

    from tavily import TavilyClient

    client = TavilyClient(api_key=TAVILY_API_KEY)
    hits = client.search(state["question"], max_results=5).get("results", [])
    new_docs = [f"{h['title']}: {h['content']}" for h in hits]

    return {
        "documents": state.get("documents", []) + new_docs,
        "steps": state["steps"] + ["web"],
    }


if __name__ == "__main__":
    q = sys.argv[1] if len(sys.argv) > 1 else "digital banking churn trends 2026"
    result = web_agent({"question": q, "documents": [], "steps": [], "revisions": 0})
    for i, doc in enumerate(result.get("documents", []), 1):
        print(f"--- result {i} ---\n{doc[:300]}\n")
