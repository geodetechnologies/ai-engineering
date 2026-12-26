"""SQLAlchemy engine, session factory and per-request session helpers.

We use the *synchronous* SQLAlchemy 2.0 API. The ingestion paths in this module
are not on the hot user request path — they run as BackgroundTasks or one-shot
admin operations — so we trade async ergonomics for simplicity and less
moving infrastructure during teaching.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from functools import lru_cache
from typing import Any

from sqlalchemy import Engine, create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker, create_async_engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings


@lru_cache
def create_engine_from_settings() -> Engine:
    """Build the global engine from ``Settings.DATABASE_URL`` (singleton)."""
    return create_engine(
        get_settings().DATABASE_URL,
        pool_pre_ping=True,
        future=True,
    )


SessionLocal = sessionmaker(
    bind=create_engine_from_settings(),
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    future=True,
)


def get_session() -> Iterator[Session]:
    """FastAPI dependency that yields a Session and closes it on exit."""
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()


# --- Session 8: async engine for the vector store --------------------------
# The RAG endpoints (ingest + search) are async and use asyncpg. The sync engine
# above stays untouched for the Session 6 ingestion paths. Both read the same
# ``DATABASE_URL``; only the driver differs.


def to_async_url(url: str) -> str:
    """Swap the driver of a Postgres URL for asyncpg (``postgresql+asyncpg``)."""
    return make_url(url).set(drivername="postgresql+asyncpg").render_as_string(
        hide_password=False
    )


def build_async_engine(url: str, **kwargs: Any) -> AsyncEngine:
    """Create an asyncpg engine for the vector store.

    No asyncpg ``register_vector`` codec on purpose: ``pgvector.sqlalchemy.Vector``
    already serialises lists to the ``'[...]'`` text form Postgres casts to
    ``vector``. Registering the binary codec too makes the two conversions clash.
    """
    return create_async_engine(to_async_url(url), pool_pre_ping=True, **kwargs)


@lru_cache
def get_async_sessionmaker() -> async_sessionmaker[AsyncSession]:
    """Lazy singleton: the engine is only built when an async route first needs it."""
    engine = build_async_engine(get_settings().DATABASE_URL)
    return async_sessionmaker(engine, expire_on_commit=False, autoflush=False)


async def get_async_session() -> AsyncIterator[AsyncSession]:
    """FastAPI dependency: one AsyncSession per request, closed on exit."""
    async with get_async_sessionmaker()() as session:
        yield session
