import logging
import time

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_async_session
from app.dependencies import get_embedder
from app.embedder import OpenAIEmbedder
from app.retriever import QueryEmbeddingFailed, semantic_search
from app.schemas import SearchRequest, SearchResponse

log = logging.getLogger(__name__)

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
async def search(
    request: SearchRequest,
    session: AsyncSession = Depends(get_async_session),
    embedder: OpenAIEmbedder | None = Depends(get_embedder),
) -> SearchResponse:
    """Return the ``k`` chunks closest to ``query`` by cosine distance."""
    if embedder is None:
        log.error("search failed: embedder unavailable")
        raise HTTPException(status_code=500, detail="Embedding service is not available.")

    t0 = time.perf_counter()
    try:
        results = await semantic_search(session, embedder, request.query, request.k)
    except QueryEmbeddingFailed as exc:
        log.error("search failed: embedding error %s", type(exc.__cause__).__name__)
        raise HTTPException(status_code=500, detail="Failed to embed the query.") from exc

    return SearchResponse(
        query=request.query,
        k=request.k,
        search_time_ms=round((time.perf_counter() - t0) * 1000),
        results=results,
    )
