# S08 — pgvector migration + semantic search endpoint

Session 08 exercise of the AI Engineering course, applied to `estimator/` on branch
`session_08` (forked locally from `session_07_live`). Teaching pace: explain every step.

## Specs

- S1 (Paso 1) "Levantar un Postgres con pgvector como dependencia declarada del proyecto."
  Verify: `docker compose exec postgres psql -U estimator -d estimator -c "SELECT version();"`
  Adapted: service is the existing `estimator-postgres` (image `pgvector/pgvector:pg16`).
- S2 (Paso 2) Alembic must "tomen la URL de conexión de la variable de entorno `DATABASE_URL`
  y para que reconozcan el tipo `vector` de pgvector", with
  `connection.dialect.ischema_names["vector"] = pgvector.sqlalchemy.Vector`.
  Adapted: Alembic already exists (sync env); no re-init.
- S3 (Paso 3) "Crea la primera migración con la extensión `vector` más dos tablas."
  `documents(id BigInteger PK, source_path Text not null, document_type String(50) not null,
  ingested_at timestamptz default now() not null, metadata JSONB default '{}' not null)`,
  index `ix_documents_source_path`; `chunks(id BigInteger PK, document_id FK documents.id
  ON DELETE CASCADE not null, chunk_type String(50) not null, content Text not null,
  embedding Vector(1536) nullable, metadata JSONB default '{}' not null, created_at timestamptz
  default now() not null)`, indexes `ix_chunks_document_id`, `ix_chunks_chunk_type`,
  `ix_chunks_metadata_gin` (gin). "No hay índice vectorial." Adapted: revision 0002 chained
  after `0001_session6_initial`.
- S4 (Paso 4) `POST /embeddings/ingest` request
  `{"source_path": "data/budgets/budget_2024_q1_fintech.json", "document_type": "historical_budget", "content": { ... }}`;
  200 `{"document_id": 42, "chunks_created": 17, "embedding_dimension": 1536, "ingestion_time_ms": 1240}`;
  409 `{"detail": "Document already ingested", "document_id": 42}`.
  "Dentro de una sola sesión async de SQLAlchemy": 1 check source_path, 2 create document,
  3 structural chunker, 4 embedder in batch ("un único `embeddings.create` con un array de
  inputs"), 5 `add_all` chunks, 6 commit. "La transacción única garantiza que un fallo en el
  embedder no deja `documents` huérfanos sin chunks."
- S5 (Paso 5) `POST /search` request `{"query": "...", "k": 5}`; response
  `{"query", "k", "search_time_ms", "results": [{"chunk_id", "document_id", "chunk_type",
  "content", "distance", "metadata"}]}`, ordered by `Chunk.embedding.cosine_distance(query_vector)`
  with `text-embedding-3-small`.
- S6 (Paso 6) `query_examples.py` calls `/search` with five queries (direct match, semantic
  rephrase, different domain, ambiguous, very specific); for each prints top-5 with
  `chunk_id`, `distance` (4 decimales), `chunk_type` and first ~120 chars of `content`.
  Runnable via docker compose run (service `estimator`). Replaces S07 `compare.py`.
- S7 Entregable: `output_examples.txt` with the script output against the program corpus;
  README section (max one page) justifying (a) two tables, (b) JSONB metadata,
  (c) cosine_distance vs L2/inner product, (d) no vector index yet.
- S8 Out of scope: vector indexes, metadata filters, hybrid search, parameter tuning.

## Tasks

- T1 S1 inline — verify pgvector Postgres container — DONE (verified, no change)
- T2 S2,S3 inline — deps (pgvector, asyncpg), env.py vector type, migration 0002, ORM models — DONE 8f450fd
- T3 S4 inline — async DB session, store/repository, refactor /embeddings/ingest, corpus split, tests — DONE b109839
- T4 S5 inline — /search endpoint + retriever, tests — DONE b109839
- T5 S6,S7 inline — query_examples.py, output_examples.txt, README section — DONE d3b27d8

## Log

- L1 User: "Basandonos en el contenido del curso que se encuentra en C:\Development\ai-engineering\curso, vamos a desarrollar el ejercicio de la sesion 8. Quiero que desarrollemos el ejercicio paso a paso, explicandome con detalle cada paso para que yo comprenda lo que hacemos."
- L2 Decisions: base = fork of `session_07_live` (local clone only, no GitHub fork/push yet);
  run everything in Docker; explain everything and execute continuously.
- L3 Corpus: user chose "Crear ~10 presupuestos JSON ficticios"; the repo already ships the
  program's fictional corpus (17 budgets in `data/budgets_sample.json`), which S7 requires;
  split into `data/budgets/BUD-2024-XXX.json` instead (user informed).
- L4 Evidence: RED 13 failed/4 passed; GREEN 17 passed; full suite 252 passed (baseline 235);
  alembic upgrade/check/downgrade roundtrip clean on host. Fix: removed asyncpg register_vector
  (clashed with pgvector.sqlalchemy text serialisation). Deviation: embeddings computed before
  INSERT (same session and atomicity, no open write tx during network call).
  T5 live run initially blocked by the missing local dotenv file; resolved by the user.
- L5 Live run: 17 documents / 60 chunks ingested; re-ingest returns 409 (SKIP); output_examples.txt
  recorded. Independent verify: S2-S8 pass (17/17, 252/252, alembic check clean, no pre-existing
  dependency upgrades in uv.lock). Native review: 3 reviewers ran, but status reconciliation timed
  out twice (provider-unavailable); not retried automatically.
