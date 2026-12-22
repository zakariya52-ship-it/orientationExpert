import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


def resolve_env_file() -> str:
    """Select .env.production when APP_ENV=production, otherwise .env."""
    app_env = os.getenv("APP_ENV", "development").strip().lower()
    if app_env == "production" and os.path.exists(".env.production"):
        return ".env.production"
    return ".env"


class Settings(BaseSettings):
    APP_ENV: str = "development"
    APP_NAME: str = "orientation-expert-v2"
    APP_VERSION: str = "2.0.0"
    LOG_LEVEL: str = "INFO"
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000

    # LLM Providers: google_gemma | meta_llama | mock
    DEFAULT_PROVIDER: str = "google_gemma"
    ENABLE_AUTO_FAILOVER: bool = False

    # Google AI Studio (Open-source Gemma models)
    GOOGLE_API_KEY: str = "GOOGLE_API_KEY"
    GEMMA_MODEL: str ="gemini-3.8-flash"
    #"gemma-4-31b-it"
    EMBEDDING_MODEL: str = "models/gemini-embedding-001"

    # GROQ
    GROQ_API_KEY: str | None = None
    ROUTER_PROVIDER: str = "groq"
    ROUTER_MODEL: str = "openai/gpt-oss-20b"

    # Meta Llama Local (Ollama)
    OLLAMA_BASE_URL: str = "http://localhost:11434"
    LLAMA_MODEL: str = "llama3.2"

    # Redis Stack
    REDIS_URL: str = "redis://localhost:6379"
    REDIS_INDEX_NAME: str = "orientation_kb_idx"
    SIMILARITY_THRESHOLD: float = 0.45
    CACHE_SIMILARITY_THRESHOLD: float = 0.92
    CACHE_TTL_SECONDS: int = 3600

    # Web Search Fallback
    WEB_SEARCH_PROVIDER: str = "tavily"
    TAVILY_API_KEY: str = "TAVILY_API_KEY"

    # Guardrails & Production Security
    RATE_LIMIT_PER_MINUTE: int = 30
    ENABLE_PII_MASKING: bool = True
    ENABLE_TOPIC_GUARD: bool = True
    ENABLE_HALLUCINATION_GUARD: bool = True

    model_config = SettingsConfigDict(
        env_file=resolve_env_file(),
        env_file_encoding="utf-8",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()
