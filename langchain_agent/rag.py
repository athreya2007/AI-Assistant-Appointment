"""RAG retrieval module backed by the persisted Chroma vector database."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import chromadb
from chromadb.api.models.Collection import Collection
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from langchain_core.tools import tool

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_DIR = PROJECT_ROOT / "chroma_db"
DEFAULT_COLLECTION = "knowledge_base"


@lru_cache(maxsize=2)
def _get_collection(
    db_dir: str = str(DEFAULT_DB_DIR),
    collection_name: str = DEFAULT_COLLECTION,
) -> Collection:
    """Open and cache the Chroma collection for fast repeated retrieval."""
    db_path = Path(db_dir)
    if not db_path.exists():
        raise FileNotFoundError(
            f"Vector database directory not found at '{db_path}'. "
            "Run 'python ingest.py' first to build it."
        )
    client = chromadb.PersistentClient(path=str(db_path))
    return client.get_collection(
        name=collection_name,
        embedding_function=DefaultEmbeddingFunction(),
    )


def retrieve_context(
    query: str,
    top_k: int = 4,
    db_dir: Path = DEFAULT_DB_DIR,
    collection_name: str = DEFAULT_COLLECTION,
) -> str:
    """Query the vector database and return formatted context chunks."""
    if not query.strip():
        return "No query provided."

    try:
        collection = _get_collection(str(db_dir), collection_name)
    except Exception as exc:
        return f"Knowledge base unavailable: {exc}"

    count = collection.count()
    if count == 0:
        return "The knowledge base is currently empty. Run 'python ingest.py' first."

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, count),
    )
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    if not docs:
        return "No relevant information found in the knowledge base."

    formatted: list[str] = []
    for idx, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
        source = meta.get("source", "unknown")
        page = meta.get("page")
        location = f"{source}, page {page}" if page is not None else str(source)
        formatted.append(
            f"[Excerpt {idx} | {location} | distance={dist:.3f}]\n{doc.strip()}"
        )
    return "\n\n---\n\n".join(formatted)


@tool
def search_knowledge_base(query: str) -> str:
    """Search Athreya's freelancer profile and AI receptionist knowledge base.

    Use this tool before answering questions about Athreya's background,
    education, technical skills, projects, freelance services, tools, ideal
    clients, engagement process, or receptionist policies.
    """
    return retrieve_context(query=query, top_k=5)
