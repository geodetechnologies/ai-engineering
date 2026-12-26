"""HTTP layer for semantic search over the persisted chunks (Session 8)."""

from __future__ import annotations

import time

import structlog
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_embedder
from app.foundation.persistence.database import get_async_session
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.retriever import QueryEmbeddingFailed, semantic_search
from app.generation.rag.schemas import SearchRequest, SearchResponse, SearchResult

log = structlog.get_logger()

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    session: AsyncSession = Depends(get_async_session),
    embedder: OpenAIEmbedder | None = Depends(get_embedder),
) -> SearchResponse:
    """Return the ``k`` chunks closest to ``query`` by cosine distance."""
    if embedder is None:
        log.error("search_failed", reason="embedder_unavailable")
        raise HTTPException(status_code=500, detail="Embedding service is not available.")

    t0 = time.perf_counter()
    try:
        hits = await semantic_search(session, embedder, request.query, request.k)
    except QueryEmbeddingFailed as exc:
        log.error("search_failed", reason="embedding_api_error", error_type=type(exc.__cause__).__name__)
        raise HTTPException(status_code=500, detail="Failed to embed the query.") from exc
    elapsed_ms = round((time.perf_counter() - t0) * 1000)

    log.info("search_done", k=request.k, results=len(hits), search_time_ms=elapsed_ms)
    return SearchResponse(
        query=request.query,
        k=request.k,
        search_time_ms=elapsed_ms,
        results=[SearchResult(**hit.__dict__) for hit in hits],
    )
