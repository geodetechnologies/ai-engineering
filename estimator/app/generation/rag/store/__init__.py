"""Vector store (Session 8): PostgreSQL + pgvector persistence of embedded chunks.

* ``pgvector_store`` — data access for ``documents`` / ``chunks`` (no commits).
* ``ingest`` — one budget -> one document + N embedded chunks in a single transaction.

No vector index yet (HNSW / IVFFlat arrive in the live session); search is an
exact sequential scan by cosine distance.
"""
