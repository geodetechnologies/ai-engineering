"""Data access for ``documents`` + ``chunks``. No commits: the caller owns the transaction."""

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models import ChunkRow, DocumentRow
from app.schemas import EmbeddedChunk, SearchResult

CHUNK_TYPE = "budget_component"


async def find_document_id(session: AsyncSession, source_path: str) -> int | None:
    stmt = select(DocumentRow.id).where(DocumentRow.source_path == source_path).limit(1)
    return (await session.execute(stmt)).scalar_one_or_none()


async def add_document_with_chunks(
    session: AsyncSession,
    *,
    source_path: str,
    document_type: str,
    metadata: dict,
    chunks: list[EmbeddedChunk],
) -> int:
    """Stage a document and its chunks (flush, no commit); return the document id."""
    document = DocumentRow(source_path=source_path, document_type=document_type, metadata_=metadata)
    session.add(document)
    await session.flush()

    session.add_all(
        ChunkRow(
            document_id=document.id,
            chunk_type=CHUNK_TYPE,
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
) -> list[SearchResult]:
    """k nearest chunks by cosine distance (`<=>`), exact scan since there is no vector index."""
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
    return [
        SearchResult(
            chunk_id=row.id,
            document_id=row.document_id,
            chunk_type=row.chunk_type,
            content=row.content,
            distance=float(row.distance),
            metadata=row.metadata_,
        )
        for row in (await session.execute(stmt)).all()
    ]
