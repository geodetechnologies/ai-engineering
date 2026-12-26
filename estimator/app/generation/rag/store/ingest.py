"""Persisted ingestion: one budget -> one document + N embedded chunks, atomically."""

from __future__ import annotations

from dataclasses import dataclass

import structlog
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.generation.rag.chunking.structural import JSONStructuralChunker
from app.generation.rag.embedding.embedder import OpenAIEmbedder
from app.generation.rag.schemas import Budget
from app.generation.rag.store.pgvector_store import add_document_with_chunks, find_document_id

log = structlog.get_logger()


class DocumentAlreadyIngested(Exception):
    """A document with the same ``source_path`` already exists."""

    def __init__(self, document_id: int) -> None:
        super().__init__(f"Document already ingested (id={document_id})")
        self.document_id = document_id


class EmbeddingFailed(Exception):
    """The embedding provider failed; nothing was written."""


@dataclass(frozen=True)
class IngestOutcome:
    document_id: int
    chunks_created: int
    embedding_dimension: int


def _document_metadata(budget: Budget) -> dict:
    """Document-level metadata: everything except the components (they become chunks)."""
    return budget.model_dump(mode="json", exclude={"components"})


async def ingest_budget(
    session: AsyncSession,
    *,
    source_path: str,
    document_type: str,
    budget: Budget,
    chunker: JSONStructuralChunker,
    embedder: OpenAIEmbedder,
) -> IngestOutcome:
    """Chunk, embed (one batch) and persist a budget in a single transaction.

    Order matters: the paid, slow embedding call happens BEFORE any INSERT, so
    no write transaction stays open while waiting on the network, and a provider
    failure leaves the database untouched. The session is committed only after
    the document and all its chunks are staged.
    """
    existing = await find_document_id(session, source_path)
    if existing is not None:
        raise DocumentAlreadyIngested(existing)

    chunks = chunker.chunk([budget])
    try:
        # Sync OpenAI SDK: run it in a worker thread so the event loop keeps serving.
        embedded = await run_in_threadpool(embedder.embed_many, chunks)
    except Exception as exc:  # noqa: BLE001 — any provider error aborts the ingest.
        await session.rollback()
        log.error(
            "vector_ingest_failed",
            reason="embedding_api_error",
            error_type=type(exc).__name__,
            error=str(exc)[:300],
        )
        raise EmbeddingFailed from exc

    document_id = await add_document_with_chunks(
        session,
        source_path=source_path,
        document_type=document_type,
        metadata=_document_metadata(budget),
        chunks=embedded,
    )
    await session.commit()
    return IngestOutcome(
        document_id=document_id,
        chunks_created=len(embedded),
        embedding_dimension=len(embedded[0].embedding),
    )
