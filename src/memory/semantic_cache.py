import json
from typing import Any, Optional

from src.core.llm import LLMRouter
from src.core.settings import get_settings
from src.memory.redis_store import RedisKnowledgeStore
from src.utils.helpers import compute_sha256, cosine_similarity
from src.utils.logger import get_logger

logger = get_logger(__name__)


class SemanticCache:
    """Semantic Cache storing previous Q&A embeddings in Redis (with in-memory fallback)."""

    _memory_cache: dict[str, dict[str, Any]] = {}

    def __init__(self, store: Optional[RedisKnowledgeStore] = None) -> None:
        self.settings = get_settings()
        self.store = store or RedisKnowledgeStore()
        self.embeddings = LLMRouter().get_embeddings()
        self.prefix = f"{self.settings.REDIS_INDEX_NAME}:semcache:"

    def lookup(
        self, query: str, country: str = "global", provider: Optional[str] = None
    ) -> Optional[dict[str, Any]]:
        query_vec = self.embeddings.embed_query(query)
        target_country = country.strip().lower()
        target_provider = (provider or self.settings.DEFAULT_PROVIDER).strip().lower()
        entries = self._get_all_entries()

        best_match: Optional[dict[str, Any]] = None
        best_score = 0.0

        for entry in entries:
            if (
                entry.get("country", "global") != target_country
                or entry.get("provider") != target_provider
            ):
                continue
            sim = cosine_similarity(query_vec, entry.get("embedding", []))
            if sim >= self.settings.CACHE_SIMILARITY_THRESHOLD and sim > best_score:
                best_score = sim
                best_match = entry["payload"]

        if best_match:
            logger.info("Semantic cache HIT", extra={"extra_data": {"similarity": round(best_score, 4)}})
        return best_match

    def store_response(
        self,
        query: str,
        country: str,
        payload: dict[str, Any],
        provider: Optional[str] = None,
    ) -> None:
        query_vec = self.embeddings.embed_query(query)
        target_country = country.strip().lower()
        target_provider = (provider or self.settings.DEFAULT_PROVIDER).strip().lower()
        key_id = compute_sha256(f"{target_country}:{target_provider}:{query}")
        cache_key = f"{self.prefix}{key_id}"

        record = {
            "query": query,
            "country": target_country,
            "provider": target_provider,
            "embedding": query_vec,
            "payload": payload,
        }

        if self.store.ensure_connected() and self.store.client:
            try:
                self.store.client.setex(
                    cache_key,
                    self.settings.CACHE_TTL_SECONDS,
                    json.dumps(record, ensure_ascii=False),
                )
                return
            except Exception as exc:
                logger.warning(f"Semantic cache Redis write failed, using memory: {exc}")
                self.store._mark_unavailable()

        self._memory_cache[cache_key] = record

    def _get_all_entries(self) -> list[dict[str, Any]]:
        if self.store.ensure_connected() and self.store.client:
            try:
                keys = self.store.client.keys(f"{self.prefix}*")
                entries = []
                for k in keys:
                    raw = self.store.client.get(k)
                    if raw:
                        entries.append(json.loads(raw))
                return entries
            except Exception as exc:
                logger.warning(f"Semantic cache Redis read failed; using memory cache: {exc}")
                self.store._mark_unavailable()
        return list(self._memory_cache.values())

    @classmethod
    def clear_memory_cache(cls) -> None:
        cls._memory_cache.clear()
