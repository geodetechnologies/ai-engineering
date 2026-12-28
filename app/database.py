from collections.abc import AsyncIterator
from functools import lru_cache
from typing import Any

from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine

from app.config import get_settings


def build_async_engine(url: str, **kwargs: Any) -> AsyncEngine:
    # No asyncpg register_vector codec: pgvector's SQLAlchemy Vector already sends
    # the '[...]' text form, and the binary codec would clash with it.
    return create_async_engine(url, pool_pre_ping=True, **kwargs)


@lru_cache
def get_async_sessionmaker() -> async_sessionmaker[AsyncSession]:
    engine = build_async_engine(get_settings().DATABASE_URL)
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def get_async_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: one AsyncSession per request."""
    async with get_async_sessionmaker()() as session:
        yield session
