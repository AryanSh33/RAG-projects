"""Retrieval half of the Voice Based RAG project, without voice or PDFs.

chunk_text is copied from that project's ingest.py. The reference is indexed in an
in-memory Chroma collection (same cosine setup), so nothing is written to disk.
"""
import uuid

import chromadb

_client = chromadb.EphemeralClient()


def chunk_text(text, size=1000, overlap=200):
    """Split text into ~size-char chunks with overlap, breaking on whitespace."""
    assert 0 <= overlap < size
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(" ", start, end)
            end = cut if cut > start + overlap else end
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = end - overlap
    return [c for c in chunks if c]


def build_index(text, size=400, overlap=80):
    """Index one reference text; small chunks because policy facts are short."""
    col = _client.create_collection(f"ref-{uuid.uuid4().hex}", metadata={"hnsw:space": "cosine"})
    chunks = chunk_text(" ".join(text.split()), size, overlap)
    col.add(ids=[str(i) for i in range(len(chunks))], documents=chunks)
    return col


def retrieve(col, query, k=3):
    """The k chunks closest to query, best first."""
    res = col.query(query_texts=[query], n_results=min(k, col.count()))
    return res["documents"][0]


if __name__ == "__main__":
    assert chunk_text("a " * 10, size=6, overlap=2)  # self-check
