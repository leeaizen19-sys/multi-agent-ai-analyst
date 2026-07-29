"""
F2 — Ingestion & vector store.
Load documents -> chunk -> embed -> store in Qdrant.
Run this once (or whenever documents change) before using the retriever agent.

Usage:
    python ingestion.py
"""
import glob
import os

from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_qdrant import QdrantVectorStore
from qdrant_client.models import Distance, VectorParams

from config import get_qdrant_client, embeddings, COLLECTION_NAME, EMBEDDING_DIM

DOCS_DIR = os.path.join(os.path.dirname(__file__), "data", "sample_docs")


def load_documents(docs_dir: str = DOCS_DIR):
    docs = []
    for path in glob.glob(os.path.join(docs_dir, "*.txt")):
        docs.extend(TextLoader(path, encoding="utf-8").load())
    return docs


def ensure_collection(client):
    existing = [c.name for c in client.get_collections().collections]
    if COLLECTION_NAME not in existing:
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )


def build_vectorstore() -> QdrantVectorStore:
    client = get_qdrant_client()
    ensure_collection(client)
    return QdrantVectorStore(
        client=client,
        collection_name=COLLECTION_NAME,
        embedding=embeddings,
    )


def ingest():
    docs = load_documents()
    if not docs:
        raise RuntimeError(f"No .txt documents found in {DOCS_DIR}")

    chunks = RecursiveCharacterTextSplitter(
        chunk_size=1000, chunk_overlap=150
    ).split_documents(docs)

    vectorstore = build_vectorstore()
    vectorstore.add_documents(chunks)
    print(f"Ingested {len(docs)} document(s) -> {len(chunks)} chunk(s) into Qdrant.")
    return vectorstore


if __name__ == "__main__":
    vs = ingest()
    # quick sanity check — Done when a similarity search returns relevant chunks
    hits = vs.similarity_search("What is this project about?", k=2)
    for h in hits:
        print("---", h.page_content[:200])
