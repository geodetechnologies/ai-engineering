"""Session 8 — persisted ingest (POST /embeddings/ingest) and semantic search (POST /search).

Integration tests against a real pgvector Postgres: an isolated ``estimator_test``
database inside the ``estimator-postgres`` container (host port 5433). The OpenAI
embedder is replaced by a deterministic fake, so no paid calls are made.
Skipped when the database is unreachable (``docker compose up -d estimator-postgres``).
"""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import async_sessionmaker
from sqlalchemy.pool import NullPool

from app.dependencies import get_embedder
from app.foundation.persistence.database import build_async_engine, get_async_session
from app.foundation.persistence.models import Base, ChunkRow, DocumentRow
from app.generation.rag.schemas import Chunk, EmbeddedChunk
from app.main import app

DIM = 1536
ADMIN_URL = os.environ.get(
    "VECTOR_TEST_ADMIN_URL",
    "postgresql+psycopg://estimator:estimator@localhost:5433/estimator",
)
TEST_DB = "estimator_test"
TEST_URL = make_url(ADMIN_URL).set(database=TEST_DB).render_as_string(hide_password=False)

BUDGETS = json.loads(
    (Path(__file__).resolve().parents[1] / "data" / "budgets_sample.json").read_text("utf-8")
)
BUDGET = BUDGETS[0]


def _unit(index: int) -> list[float]:
    vector = [0.0] * DIM
    vector[index] = 1.0
    return vector


class FakeEmbedder:
    """Deterministic stand-in for ``OpenAIEmbedder``; records every call."""

    def __init__(self, *, fail: bool = False, query_vector: list[float] | None = None) -> None:
        self.fail = fail
        self.query_vector = query_vector or _unit(0)
        self.many_calls: list[list[str]] = []
        self.one_calls: list[str] = []

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        self.many_calls.append([c.text for c in chunks])
        if self.fail:
            raise RuntimeError("embedding API down")
        return [
            EmbeddedChunk(**c.model_dump(), embedding=_unit(i % DIM))
            for i, c in enumerate(chunks)
        ]

    def embed_one(self, text_: str) -> list[float]:
        self.one_calls.append(text_)
        if self.fail:
            raise RuntimeError("embedding API down")
        return self.query_vector


@pytest.fixture(scope="module")
def test_db_engine():
    admin = create_engine(ADMIN_URL, isolation_level="AUTOCOMMIT", poolclass=NullPool)
    try:
        with admin.connect() as conn:
            exists = conn.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :n"), {"n": TEST_DB}
            ).scalar()
            if not exists:
                conn.execute(text(f'CREATE DATABASE "{TEST_DB}"'))
    except Exception as exc:  # noqa: BLE001 — any connection problem means "no DB here".
        pytest.skip(f"pgvector Postgres not reachable at {ADMIN_URL}: {type(exc).__name__}")
    finally:
        admin.dispose()

    engine = create_engine(TEST_URL, poolclass=NullPool)
    with engine.begin() as conn:
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
    # Recreate only the vector-store tables so they mirror the current models.
    Base.metadata.drop_all(engine, tables=[ChunkRow.__table__, DocumentRow.__table__])
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db(test_db_engine):
    with test_db_engine.begin() as conn:
        conn.execute(text("TRUNCATE documents, chunks RESTART IDENTITY CASCADE"))
    return test_db_engine


def _counts(engine) -> tuple[int, int]:
    with engine.connect() as conn:
        docs = conn.execute(text("SELECT count(*) FROM documents")).scalar_one()
        chunks = conn.execute(text("SELECT count(*) FROM chunks")).scalar_one()
    return docs, chunks


@pytest.fixture
def make_client(db):
    """Build a TestClient wired to the test DB and the given embedder."""
    engine = build_async_engine(TEST_URL, poolclass=NullPool)
    maker = async_sessionmaker(engine, expire_on_commit=False)

    async def _session():
        async with maker() as session:
            yield session

    def _factory(embedder):
        app.dependency_overrides[get_async_session] = _session
        app.dependency_overrides[get_embedder] = lambda: embedder
        return TestClient(app)

    yield _factory
    app.dependency_overrides.clear()


def _ingest_payload(budget=BUDGET, source_path="data/budgets/BUD-2024-001.json"):
    return {
        "source_path": source_path,
        "document_type": "historical_budget",
        "content": budget,
    }


# ---------------------------------------------------------------- S4 — ingest


def test_ingest_persists_document_and_chunks_in_one_batch(make_client, db):
    embedder = FakeEmbedder()
    response = make_client(embedder).post("/embeddings/ingest", json=_ingest_payload())

    assert response.status_code == 200, response.text
    body = response.json()
    n_components = len(BUDGET["components"])
    assert set(body) == {"document_id", "chunks_created", "embedding_dimension", "ingestion_time_ms"}
    assert isinstance(body["document_id"], int)
    assert body["chunks_created"] == n_components
    assert body["embedding_dimension"] == DIM
    assert isinstance(body["ingestion_time_ms"], int) and body["ingestion_time_ms"] >= 0
    # One batched embedder call carrying every chunk, never chunk by chunk.
    assert len(embedder.many_calls) == 1 and len(embedder.many_calls[0]) == n_components

    with db.connect() as conn:
        doc = conn.execute(
            text("SELECT id, source_path, document_type, metadata FROM documents")
        ).one()
        rows = conn.execute(
            text(
                "SELECT document_id, chunk_type, content, vector_dims(embedding), metadata "
                "FROM chunks ORDER BY id"
            )
        ).all()
    assert doc.id == body["document_id"]
    assert doc.source_path == "data/budgets/BUD-2024-001.json"
    assert doc.document_type == "historical_budget"
    assert doc.metadata["budget_id"] == BUDGET["budget_id"]
    assert len(rows) == n_components
    for row, component in zip(rows, BUDGET["components"]):
        assert row.document_id == doc.id
        assert row.chunk_type == "budget_component"
        assert component["name"] in row.content
        assert row[3] == DIM
        assert row.metadata["chunk_id"] == f"{BUDGET['budget_id']}::{component['component_id']}"
        assert row.metadata["component_id"] == component["component_id"]


def test_ingest_duplicate_source_path_returns_409_and_changes_nothing(make_client, db):
    embedder = FakeEmbedder()
    client = make_client(embedder)
    first = client.post("/embeddings/ingest", json=_ingest_payload()).json()
    before = _counts(db)

    response = client.post("/embeddings/ingest", json=_ingest_payload())

    assert response.status_code == 409
    assert response.json() == {
        "detail": "Document already ingested",
        "document_id": first["document_id"],
    }
    assert _counts(db) == before
    assert len(embedder.many_calls) == 1  # no paid embedding for a duplicate


class RacingEmbedder(FakeEmbedder):
    """While the first request is embedding, a second real HTTP request for the
    same source_path runs to completion and wins the race."""

    def __init__(self, payload: dict) -> None:
        super().__init__()
        self.payload, self.inner_response = payload, None

    def embed_many(self, chunks):
        if self.inner_response is None:
            self.inner_response = "running"  # the nested request embeds normally
            self.inner_response = TestClient(app).post("/embeddings/ingest", json=self.payload)
        return super().embed_many(chunks)


def test_concurrent_ingest_same_source_path_one_200_one_409(make_client, db):
    payload = _ingest_payload()
    embedder = RacingEmbedder(payload)

    loser = make_client(embedder).post("/embeddings/ingest", json=payload)
    winner = embedder.inner_response

    assert winner.status_code == 200, winner.text
    assert loser.status_code == 409
    assert loser.json() == {
        "detail": "Document already ingested",
        "document_id": winner.json()["document_id"],
    }
    # Exactly one document with one complete set of chunks (the winner's).
    assert _counts(db) == (1, len(BUDGET["components"]))
    with db.connect() as conn:
        owners = conn.execute(text("SELECT DISTINCT document_id FROM chunks")).scalars().all()
    assert owners == [winner.json()["document_id"]]


def test_ingest_embedder_failure_leaves_no_orphan_document(make_client, db):
    response = make_client(FakeEmbedder(fail=True)).post(
        "/embeddings/ingest", json=_ingest_payload()
    )

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to generate embeddings."}
    assert _counts(db) == (0, 0)


def test_ingest_without_embedder_returns_500_unchanged(make_client, db):
    response = make_client(None).post("/embeddings/ingest", json=_ingest_payload())

    assert response.status_code == 500
    assert response.json() == {"detail": "Embedding service is not available."}
    assert _counts(db) == (0, 0)


@pytest.mark.parametrize(
    "mutate",
    [
        lambda p: p.pop("source_path"),
        lambda p: p.update(source_path="   "),
        lambda p: p.update(document_type="x" * 51),
        lambda p: p["content"].update(components=[]),
    ],
    ids=["missing-source", "blank-source", "long-type", "no-components"],
)
def test_ingest_invalid_payload_returns_422_and_writes_nothing(make_client, db, mutate):
    payload = copy.deepcopy(_ingest_payload())
    mutate(payload)
    embedder = FakeEmbedder()

    response = make_client(embedder).post("/embeddings/ingest", json=payload)

    assert response.status_code == 422
    assert _counts(db) == (0, 0)
    assert embedder.many_calls == []


# ---------------------------------------------------------------- S5 — search


def _seed_two_budgets(client):
    for budget in BUDGETS[:2]:
        response = client.post(
            "/embeddings/ingest",
            json=_ingest_payload(budget, f"data/budgets/{budget['budget_id']}.json"),
        )
        assert response.status_code == 200, response.text


def test_search_returns_k_nearest_by_cosine_distance(make_client, db):
    # FakeEmbedder gives chunk i of each budget the unit vector e_i; the query is
    # e_1, so the two "second component" chunks are exact matches (distance 0).
    embedder = FakeEmbedder(query_vector=_unit(1))
    client = make_client(embedder)
    _seed_two_budgets(client)

    response = client.post("/search", json={"query": "OAuth for fintech", "k": 3})

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == {"query", "k", "search_time_ms", "results"}
    assert body["query"] == "OAuth for fintech"
    assert body["k"] == 3
    assert isinstance(body["search_time_ms"], int) and body["search_time_ms"] >= 0
    assert embedder.one_calls == ["OAuth for fintech"]

    results = body["results"]
    assert len(results) == 3
    for result in results:
        assert set(result) == {
            "chunk_id", "document_id", "chunk_type", "content", "distance", "metadata"
        }
        assert result["chunk_type"] == "budget_component"
    distances = [r["distance"] for r in results]
    assert distances == sorted(distances)
    assert distances[:2] == pytest.approx([0.0, 0.0], abs=1e-6)
    assert distances[2] == pytest.approx(1.0, abs=1e-6)  # orthogonal vectors
    exact = {r["metadata"]["component_id"] for r in results[:2]}
    assert exact == {BUDGETS[0]["components"][1]["component_id"],
                     BUDGETS[1]["components"][1]["component_id"]}


def test_search_k_larger_than_corpus_returns_every_chunk(make_client, db):
    client = make_client(FakeEmbedder())
    _seed_two_budgets(client)
    total = sum(len(b["components"]) for b in BUDGETS[:2])

    response = client.post("/search", json={"query": "anything", "k": 50})

    assert response.status_code == 200
    assert len(response.json()["results"]) == total


def test_search_default_k_is_5(make_client, db):
    client = make_client(FakeEmbedder())
    _seed_two_budgets(client)

    response = client.post("/search", json={"query": "anything"})

    assert response.status_code == 200
    assert response.json()["k"] == 5
    assert len(response.json()["results"]) == 5


@pytest.mark.parametrize(
    "payload",
    [{"query": "   ", "k": 5}, {"query": "x", "k": 0}, {"query": "x", "k": 51}, {"k": 5}],
    ids=["blank-query", "k-zero", "k-too-large", "missing-query"],
)
def test_search_invalid_payload_returns_422(make_client, db, payload):
    embedder = FakeEmbedder()
    response = make_client(embedder).post("/search", json=payload)

    assert response.status_code == 422
    assert embedder.one_calls == []


def test_search_embedder_failure_returns_500(make_client, db):
    response = make_client(FakeEmbedder(fail=True)).post("/search", json={"query": "x"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Failed to embed the query."}


def test_search_without_embedder_returns_500(make_client, db):
    response = make_client(None).post("/search", json={"query": "x"})

    assert response.status_code == 500
    assert response.json() == {"detail": "Embedding service is not available."}
