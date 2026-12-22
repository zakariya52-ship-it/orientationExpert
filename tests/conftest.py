import os

import pytest

os.environ["APP_ENV"] = "development"
os.environ["DEFAULT_PROVIDER"] = "mock"
os.environ["REDIS_URL"] = "redis://localhost:6399"  # Force clean in-memory mode in unit tests

from src.ingestion.ingest import ingest_directory
from src.memory.redis_store import RedisKnowledgeStore
from src.memory.semantic_cache import SemanticCache


@pytest.fixture(autouse=True)
def clean_memory_state():
    RedisKnowledgeStore.clear_memory_fallback()
    SemanticCache.clear_memory_cache()
    store = RedisKnowledgeStore()
    ingest_directory("data/knowledge_base", store=store)
    yield store
    RedisKnowledgeStore.clear_memory_fallback()
    SemanticCache.clear_memory_cache()
