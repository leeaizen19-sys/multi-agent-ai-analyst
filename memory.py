"""
F10 — Long-term memory.
A separate Qdrant collection storing past Q/A turns. Before the
supervisor routes, we pull the most similar past turns so the system can
answer follow-ups like "and the previous year?".
"""
from qdrant_client.models import Distance, VectorParams

from langchain_qdrant import QdrantVectorStore

from config import get_qdrant_client, embeddings, MEMORY_COLLECTION_NAME, EMBEDDING_DIM

_memory_store = None


def _get_memory_store() -> QdrantVectorStore:
    global _memory_store
    if _memory_store is None:
        client = get_qdrant_client()
        existing = [c.name for c in client.get_collections().collections]
        if MEMORY_COLLECTION_NAME not in existing:
            client.create_collection(
                collection_name=MEMORY_COLLECTION_NAME,
                vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
            )
        _memory_store = QdrantVectorStore(
            client=client, collection_name=MEMORY_COLLECTION_NAME, embedding=embeddings
        )
    return _memory_store


def remember_turn(question: str, answer: str) -> None:
    """Call after every finished turn to store it for future follow-ups."""
    store = _get_memory_store()
    store.add_texts([f"Q: {question}\nA: {answer}"])


def recall_relevant(question: str, k: int = 3) -> list[str]:
    """Call before routing a new question to pull relevant past turns."""
    store = _get_memory_store()
    try:
        hits = store.similarity_search(question, k=k)
    except Exception:
        return []  # empty memory collection on first run
    return [h.page_content for h in hits]


if __name__ == "__main__":
    remember_turn("How many customers churned in Q1-2026?", "41 customers churned.")
    print(recall_relevant("what about the previous quarter?"))
