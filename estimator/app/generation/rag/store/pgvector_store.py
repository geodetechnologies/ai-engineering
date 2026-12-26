"""Data access for the pgvector store: ``documents`` + ``chunks`` tables.

Pure persistence: no chunking, no embedding, no commits. The caller owns the
transaction, so several calls compose into one atomic unit of work.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.foundation.persistence.models import ChunkRow, DocumentRow
from app.generation.rag.schemas import EmbeddedChunk

# The structural chunker emits one chunk per budget component.
BUDGET_COMPONENT = "budget_component"


@dataclass(frozen=True)
class ChunkHit:
    """One nearest-neighbour row returned by :func:`nearest_chunks`."""

    chunk_id: int
    document_id: int
    chunk_type: str
    content: str
    distance: float
    metadata: dict


async def find_document_id(session: AsyncSession, source_path: str) -> int | None:
    """Return the id of the document already ingested from ``source_path``, if any."""
    stmt = select(DocumentRow.id).where(DocumentRow.source_path == source_path).limit(1)
    return (await session.execute(stmt)).scalar_one_or_none()


async def add_document_with_chunks(
    session: AsyncSession,
    *,
    source_path: str,
    document_type: str,
    metadata: dict,
    chunks: list[EmbeddedChunk],
    chunk_type: str = BUDGET_COMPONENT,
) -> int:
    """Stage one document and all its embedded chunks; return the new document id.

    ``flush`` sends the INSERTs inside the caller's open transaction (so the
    document id is known) but does NOT commit: a later failure rolls everything back.
    """
    document = DocumentRow(source_path=source_path, document_type=document_type, metadata_=metadata)
    session.add(document)
    await session.flush()

    session.add_all(
        ChunkRow(
            document_id=document.id,
            chunk_type=chunk_type,
            content=chunk.text,
            embedding=chunk.embedding,
            metadata_={**chunk.metadata, "chunk_id": chunk.chunk_id, "token_count": chunk.token_count},
        )
        for chunk in chunks
    )
    await session.flush()
    return document.id


async def nearest_chunks(
    session: AsyncSession, query_vector: list[float], k: int
) -> list[ChunkHit]:
    """k nearest chunks by cosine distance (pgvector ``<=>``), closest first.

    No vector index exists yet, so Postgres runs an exact sequential scan.
    The same ``cosine_distance`` expression is used in SELECT and ORDER BY so a
    future HNSW index built with ``vector_cosine_ops`` matches the operator.
    """
    distance = ChunkRow.embedding.cosine_distance(query_vector)
    stmt = (
        select(
            ChunkRow.id,
            ChunkRow.document_id,
            ChunkRow.chunk_type,
            ChunkRow.content,
            ChunkRow.metadata_,
            distance.label("distance"),
        )
        .where(ChunkRow.embedding.is_not(None))
        .order_by(distance)
        .limit(k)
    )
    rows = (await session.execute(stmt)).all()
    return [
        ChunkHit(
            chunk_id=row.id,
            document_id=row.document_id,
            chunk_type=row.chunk_type,
            content=row.content,
            distance=float(row.distance),
            metadata=row.metadata_,
        )
        for row in rows
    ]
