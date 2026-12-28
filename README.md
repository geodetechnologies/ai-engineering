# Sesión 08 — pgvector y búsqueda semántica

Servicio FastAPI mínimo que persiste presupuestos históricos como embeddings en Postgres + pgvector y
los consulta por similitud. Solo contiene el ejercicio de la Sesión 08.

```
POST /embeddings/ingest   {"source_path", "document_type", "content": <Budget>}
  200 {"document_id", "chunks_created", "embedding_dimension", "ingestion_time_ms"}
  409 {"detail": "Document already ingested", "document_id"} · 422 validación · 500 embeddings
POST /search              {"query", "k": 1-50 (por defecto 5)}
  200 {"query", "k", "search_time_ms", "results": [{"chunk_id", "document_id", "chunk_type",
       "content", "distance", "metadata"}]} · 422 validación · 500 embeddings
GET  /health
```

Modelo de embeddings: `text-embedding-3-small` (1536 dimensiones). La ingesta trocea (un chunk por
componente del presupuesto), embebe en **un único batch** y guarda documento + chunks en **una sola
transacción**: si el proveedor falla no queda ningún documento huérfano. Los embeddings se calculan
antes del primer INSERT para no mantener una transacción de escritura abierta durante la llamada de red.

## Quickstart

```bash
cp .env.example .env          # rellena OPENAI_API_KEY (sin ella, ingest/search responden 500)
docker compose up -d --wait   # Postgres (host 5434) + API (host 8010); aplica migraciones al arrancar
docker compose run --rm ai_service python scripts/ingest_budgets.py   # 17 presupuestos (idempotente)
docker compose run --rm ai_service python query_examples.py           # 5 consultas, top-5
curl -s localhost:8010/health
```

Ingesta y consultas llaman a OpenAI (coste mínimo). Tests (no llaman a OpenAI; usan un embedder falso y
la base aislada `estimator_test` del Postgres de compose):

```bash
docker compose up -d --wait postgres
uv run pytest
```

Migraciones: `docker compose run --rm ai_service alembic upgrade head` (y `alembic check` para detectar
deriva entre modelos y esquema).

## Decisiones de esquema

**(a) Dos tablas, no una.** Un presupuesto produce N chunks. Una sola tabla duplicaría la metadata del
documento en cada fila y perdería integridad referencial. Con `documents` 1—N `chunks` y
`ON DELETE CASCADE`, borrar un presupuesto borra sus chunks sin lógica aplicativa, y el `source_path`
identifica el documento una sola vez (de ahí el 409).

**(b) `metadata` JSONB además de columnas.** Lo estable y siempre presente (tipo de documento, tipo de
chunk, fechas, FK) va en columnas tipadas. Lo variable o que el chunker puede enriquecer (sector,
tecnología, complejidad, horas, ids de componente) va en JSONB: añadir una clave no exige migración, y el
índice GIN permite filtrar por claves arbitrarias cuando se necesite. En el ORM el atributo es
`metadata_`, porque `metadata` está reservado por SQLAlchemy.

**(c) `cosine_distance` (`<=>`) y no L2 ni producto interno.** Los embeddings de OpenAI están
normalizados (norma 1), así que las tres métricas producen el mismo ranking. Elegimos coseno porque es
la convención en RAG, su rango es interpretable (0 = misma dirección, 1 = ortogonal) y, sobre todo,
para alinear la consulta con un futuro índice HNSW `vector_cosine_ops`: si el operador de la consulta y
la operator class del índice no coinciden, Postgres ignora el índice en silencio y hace un sequential scan.

**(d) Sin índice vectorial todavía.** Es deliberado. Con 17 documentos y unas decenas de chunks, el
sequential scan exacto (KNN) responde en milisegundos, y es la línea base contra la que se mide el
impacto de HNSW (que además convierte la búsqueda en aproximada, ANN). Solo existen índices no
vectoriales: único en `source_path`, btree en `document_id` y `chunk_type`, y GIN en `metadata`.

**Duplicados y concurrencia.** El enunciado define `ix_documents_source_path` como índice normal, pero
comprobar-y-luego-insertar no basta: dos ingestas simultáneas del mismo `source_path` pasan ambas la
comprobación (entre medias hay una llamada de red a OpenAI). Por eso la migración lo crea como
`UNIQUE`; la petición que pierde la carrera recibe un `IntegrityError`, hace rollback y responde 409 con
el `document_id` ganador. La comprobación previa se mantiene solo para no pagar embeddings de un
duplicado evidente. El test `test_concurrent_ingest_same_source_path_one_200_one_409` lo cubre con dos
peticiones HTTP reales.
