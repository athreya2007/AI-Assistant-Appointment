"""Ingest documents from the ``docs`` folder into a persistent Chroma vector database."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction
from docx import Document as DocxDocument
from dotenv import load_dotenv
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DOCS_DIR = BASE_DIR / "docs"
DEFAULT_DB_DIR = BASE_DIR / "chroma_db"
DEFAULT_COLLECTION = "knowledge_base"
SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md", ".docx"}


@dataclass(frozen=True)
class LoadedSection:
    """Extracted text segment with source metadata before chunking."""

    text: str
    metadata: dict[str, str | int]


def normalize_text(text: str) -> str:
    """Clean PDF/document whitespace while preserving paragraph boundaries."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_pdf(file_path: Path, rel_path: str) -> list[LoadedSection]:
    """Extract text page-by-page from a PDF file."""
    reader = PdfReader(str(file_path))
    sections: list[LoadedSection] = []
    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        cleaned = normalize_text(raw_text)
        if not cleaned:
            continue
        sections.append(
            LoadedSection(
                text=cleaned,
                metadata={
                    "source": rel_path,
                    "file_type": ".pdf",
                    "page": page_num,
                },
            )
        )
    return sections


def load_docx(file_path: Path, rel_path: str) -> list[LoadedSection]:
    """Extract paragraphs and tables from a Word (.docx) document."""
    doc = DocxDocument(str(file_path))
    parts: list[str] = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells if cell.text.strip()]
            if cells:
                parts.append(" | ".join(cells))
    cleaned = normalize_text("\n\n".join(parts))
    if not cleaned:
        return []
    return [
        LoadedSection(
            text=cleaned,
            metadata={"source": rel_path, "file_type": ".docx"},
        )
    ]


def load_text_file(file_path: Path, rel_path: str) -> list[LoadedSection]:
    """Load a plain text or Markdown file."""
    cleaned = normalize_text(file_path.read_text(encoding="utf-8", errors="replace"))
    if not cleaned:
        return []
    return [
        LoadedSection(
            text=cleaned,
            metadata={"source": rel_path, "file_type": file_path.suffix.lower()},
        )
    ]


def load_documents(docs_dir: Path) -> list[LoadedSection]:
    """Recursively load all supported documents from ``docs_dir``."""
    if not docs_dir.exists():
        raise FileNotFoundError(f"Docs directory not found: {docs_dir}")

    loaders = {
        ".pdf": load_pdf,
        ".docx": load_docx,
        ".txt": load_text_file,
        ".md": load_text_file,
    }

    sections: list[LoadedSection] = []
    for file_path in sorted(docs_dir.rglob("*")):
        if not file_path.is_file():
            continue
        ext = file_path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            continue
        rel_path = file_path.relative_to(docs_dir).as_posix()
        sections.extend(loaders[ext](file_path, rel_path))
    return sections


def chunk_sections(
    sections: Iterable[LoadedSection],
    chunk_size: int,
    chunk_overlap: int,
) -> tuple[list[str], list[dict[str, str | int]], list[str]]:
    """Split extracted sections into overlapping chunks with deterministic IDs."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    documents: list[str] = []
    metadatas: list[dict[str, str | int]] = []
    ids: list[str] = []

    for section in sections:
        chunks = splitter.split_text(section.text)
        page = section.metadata.get("page")
        page_tag = f"p{page}" if page is not None else "doc"
        for idx, chunk in enumerate(chunks):
            chunk_text = chunk.strip()
            if not chunk_text:
                continue
            meta = dict(section.metadata)
            meta["chunk_index"] = idx
            documents.append(chunk_text)
            metadatas.append(meta)
            ids.append(f"{section.metadata['source']}::{page_tag}::c{idx}")

    return documents, metadatas, ids


def ingest(
    docs_dir: Path,
    db_dir: Path,
    collection_name: str,
    chunk_size: int = 700,
    chunk_overlap: int = 120,
    append: bool = False,
) -> int:
    """Load, chunk, embed, and store documents into a persistent Chroma collection."""
    sections = load_documents(docs_dir)
    if not sections:
        raise ValueError(f"No readable documents found in {docs_dir}")

    documents, metadatas, ids = chunk_sections(
        sections, chunk_size=chunk_size, chunk_overlap=chunk_overlap
    )
    if not documents:
        raise ValueError(f"Documents in {docs_dir} produced zero text chunks")

    db_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=str(db_dir))
    embedding_fn = DefaultEmbeddingFunction()

    if not append:
        existing = {c.name for c in client.list_collections()}
        if collection_name in existing:
            client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )

    batch_size = 100
    for start in range(0, len(documents), batch_size):
        end = start + batch_size
        collection.upsert(
            documents=documents[start:end],
            metadatas=metadatas[start:end],
            ids=ids[start:end],
        )

    return collection.count()


def query_collection(
    db_dir: Path,
    collection_name: str,
    query_text: str,
    top_k: int = 3,
) -> None:
    """Run a quick similarity search against the persisted collection."""
    client = chromadb.PersistentClient(path=str(db_dir))
    collection = client.get_collection(
        name=collection_name,
        embedding_function=DefaultEmbeddingFunction(),
    )
    results = collection.query(query_texts=[query_text], n_results=top_k)
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    print(f"\nTop {len(docs)} results for: {query_text!r}")
    for rank, (doc, meta, dist) in enumerate(zip(docs, metas, distances), start=1):
        source = meta.get("source", "unknown")
        page = meta.get("page")
        loc = f"{source} (page {page})" if page is not None else str(source)
        print(f"\n[{rank}] {loc} | distance={dist:.4f}")
        print(doc)


def parse_args() -> argparse.Namespace:
    """Parse CLI options for document ingestion and optional test querying."""
    parser = argparse.ArgumentParser(
        description="Convert documents in docs/ into a persistent Chroma vector database."
    )
    parser.add_argument("--docs-dir", type=Path, default=DEFAULT_DOCS_DIR)
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--collection", type=str, default=DEFAULT_COLLECTION)
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--chunk-overlap", type=int, default=120)
    parser.add_argument(
        "--append",
        action="store_true",
        help="Upsert into the existing collection instead of rebuilding it cleanly.",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional test query to run after ingestion.",
    )
    parser.add_argument("--top-k", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    """Entry point for CLI execution."""
    load_dotenv()
    args = parse_args()
    total_chunks = ingest(
        docs_dir=args.docs_dir,
        db_dir=args.db_dir,
        collection_name=args.collection,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        append=args.append,
    )
    print(
        f"Ingested {total_chunks} chunks into collection '{args.collection}' "
        f"at '{args.db_dir}'."
    )
    if args.query:
        query_collection(
            db_dir=args.db_dir,
            collection_name=args.collection,
            query_text=args.query,
            top_k=args.top_k,
        )


if __name__ == "__main__":
    main()
