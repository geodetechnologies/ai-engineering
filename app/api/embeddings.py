import logging
import time

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy.ext.asyncio import AsyncSession

from app.database import get_async_session
from app.dependencies import get_embedder
from app.embedder import OpenAIEmbedder
from app.ingest import DocumentAlreadyIngested, EmbeddingFailed, ingest_budget
from app.schemas import IngestRequest, IngestResponse

log = logging.getLogger(__name__)

router = APIRouter(prefix="/embeddings", tags=["embeddings"])


@router.post(
    "/ingest",
    response_model=IngestResponse,
    responses={409: {"description": "Document already ingested (body carries document_id)."}},
)
async def ingest(
    request: IngestRequest,
    session: AsyncSession = Depends(get_async_session),
    embedder: OpenAIEmbedder | None = Depends(get_embedder),
) -> IngestResponse | JSONResponse:
    """Persist one budget as a document + embedded chunks in a single transaction."""
    if embedder is None:
        log.error("ingest failed: embedder unavailable")
        raise HTTPException(status_code=500, detail="Embedding service is not available.")

    t0 = time.perf_counter()
    try:
        outcome = await ingest_budget(
            session,
            source_path=request.source_path,
            document_type=request.document_type,
            budget=request.content,
            embedder=embedder,
        )
    except DocumentAlreadyIngested as exc:
        return JSONResponse(
            status_code=409,
            content={"detail": "Document already ingested", "document_id": exc.document_id},
        )
    except EmbeddingFailed as exc:
        raise HTTPException(status_code=500, detail="Failed to generate embeddings.") from exc

    return IngestResponse(
        document_id=outcome.document_id,
        chunks_created=outcome.chunks_created,
        embedding_dimension=outcome.embedding_dimension,
        ingestion_time_ms=round((time.perf_counter() - t0) * 1000),
    )
