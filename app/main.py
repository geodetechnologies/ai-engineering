import logging

from fastapi import FastAPI

from app.api.embeddings import router as embeddings_router
from app.api.search import router as search_router

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

app = FastAPI(title="Session 08 - pgvector semantic search")
app.include_router(embeddings_router)
app.include_router(search_router)


@app.get("/health")
async def health() -> dict:
    return {"status": "healthy"}
