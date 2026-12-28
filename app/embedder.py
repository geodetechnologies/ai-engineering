import logging
import time

from openai import OpenAI, RateLimitError

from app.schemas import Chunk, EmbeddedChunk

log = logging.getLogger(__name__)

MODEL = "text-embedding-3-small"
BATCH_SIZE = 100
# Seconds to wait before each retry after a rate limit.
_RETRY_BACKOFF_SECONDS = (1, 2, 4)


class OpenAIEmbedder:
    """Batched ``embeddings.create`` wrapper with retry on rate limits."""

    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def embed_one(self, text: str) -> list[float]:
        return self._create([text])[0]

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        embedded: list[EmbeddedChunk] = []
        for start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[start : start + BATCH_SIZE]
            vectors = self._create([chunk.text for chunk in batch])
            for chunk, vector in zip(batch, vectors):
                embedded.append(EmbeddedChunk(**chunk.model_dump(), embedding=vector))
        return embedded

    def _create(self, texts: list[str]) -> list[list[float]]:
        last_error: RateLimitError | None = None
        for wait in (0, *_RETRY_BACKOFF_SECONDS):
            if wait:
                time.sleep(wait)
            try:
                response = self._client.embeddings.create(model=MODEL, input=texts)
                return [item.embedding for item in response.data]
            except RateLimitError as exc:
                last_error = exc
                log.warning("embedding rate limited, retrying")
        raise last_error  # type: ignore[misc]
