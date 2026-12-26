"""Semantic retriever: embed the query, then ask pgvector for the k nearest chunks.

The query MUST be embedded with the same model used at ingest time
(``text-embedding-3-small``): vectors from different models live in different
spaces and their distances are meaningless.
"""

from __future__ import annotations

from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.store.pgvector_store import ChunkHit, nearest_chunks


class QueryEmbeddingFailed(Exception):
    """The embedding provider failed for the search query."""


async def semantic_search(
    session: AsyncSession, embedder: OpenAIEmbedder, query: str, k: int
) -> list[ChunkHit]:
    """Return the ``k`` chunks closest to ``query`` by cosine distance."""
    try:
        query_vector = await run_in_threadpool(embedder.embed_one, query)
    except Exception as exc:  # noqa: BLE001 — any provider error becomes one domain error.
        raise QueryEmbeddingFailed from exc
    return await nearest_chunks(session, query_vector, k)
