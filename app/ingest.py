"""One budget -> one document + N embedded chunks, atomically."""

import logging
from dataclasses import dataclass

from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession
from starlette.concurrency import run_in_threadpool

from app.chunker import chunk_budget
from app.embedder import OpenAIEmbedder
from app.schemas import Budget
from app.store import add_document_with_chunks, find_document_id

log = logging.getLogger(__name__)


class DocumentAlreadyIngested(Exception):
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


async def ingest_budget(
    session: AsyncSession,
    *,
    source_path: str,
    document_type: str,
    budget: Budget,
    embedder: OpenAIEmbedder,
) -> IngestOutcome:
    """Chunk, embed (one batch) and persist a budget in a single transaction.

    The early lookup only avoids paying to embed an obvious duplicate; its read
    transaction ends before the network call. Race safety comes from the UNIQUE
    index on ``source_path``: a losing INSERT rolls back and reports the winner.
    """
    existing = await find_document_id(session, source_path)
    await session.rollback()  # end the read transaction, release the connection
    if existing is not None:
        raise DocumentAlreadyIngested(existing)

    chunks = chunk_budget(budget)
    try:
        # Sync OpenAI SDK: run it in a worker thread so the event loop keeps serving.
        embedded = await run_in_threadpool(embedder.embed_many, chunks)
    except Exception as exc:  # noqa: BLE001 - any provider error aborts the ingest
        await session.rollback()
        log.error("ingest failed: embedding error %s: %s", type(exc).__name__, str(exc)[:300])
        raise EmbeddingFailed from exc

    try:
        document_id = await add_document_with_chunks(
            session,
            source_path=source_path,
            document_type=document_type,
            # Everything except the components, which become chunks.
            metadata=budget.model_dump(mode="json", exclude={"components"}),
            chunks=embedded,
        )
        await session.commit()
    except IntegrityError:
        # Lost the race: another request committed this source_path meanwhile.
        await session.rollback()
        winner = await find_document_id(session, source_path)
        await session.rollback()
        if winner is None:  # not a duplicate after all: surface the real error
            raise
        log.info("ingest race lost, winner document_id=%s", winner)
        raise DocumentAlreadyIngested(winner) from None
    return IngestOutcome(
        document_id=document_id,
        chunks_created=len(embedded),
        embedding_dimension=len(embedded[0].embedding),
    )
