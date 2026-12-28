"""Embed the query, then ask pgvector for the k nearest chunks.

The query must use the same model as ingest (text-embedding-3-small); vectors
from different models are not comparable.
"""

from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.embedder import OpenAIEmbedder
from app.schemas import SearchResult
from app.store import nearest_chunks


class QueryEmbeddingFailed(Exception):
    """The embedding provider failed for the search query."""


async def semantic_search(
    session: AsyncSession, embedder: OpenAIEmbedder, query: str, k: int
) -> list[SearchResult]:
    try:
        query_vector = await run_in_threadpool(embedder.embed_one, query)
    except Exception as exc:  # noqa: BLE001 - any provider error becomes one domain error
        raise QueryEmbeddingFailed from exc
    return await nearest_chunks(session, query_vector, k)
