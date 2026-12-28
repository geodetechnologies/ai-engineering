import logging
from functools import lru_cache

from openai import OpenAI

from app.config import get_settings
from app.embedder import OpenAIEmbedder

log = logging.getLogger(__name__)


@lru_cache
def get_embedder() -> OpenAIEmbedder | None:
    """``None`` without OPENAI_API_KEY; the routes map that to a 500."""
    api_key = get_settings().OPENAI_API_KEY
    if not api_key:
        log.warning("embedder disabled: OPENAI_API_KEY is not set")
        return None
    return OpenAIEmbedder(OpenAI(api_key=api_key))
