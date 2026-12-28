from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    # Optional: without a key the app starts and embedding routes answer 500.
    OPENAI_API_KEY: str | None = None
    DATABASE_URL: str = "postgresql+asyncpg://estimator:estimator@localhost:5434/estimator"


@lru_cache
def get_settings() -> Settings:
    return Settings()
