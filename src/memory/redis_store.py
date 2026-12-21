import json
import time
from typing import Any, Optional

try:
    import redis
except ImportError:
    redis = None  # type: ignore
from src.core.llm import LLMRouter
from src.core.settings import get_settings
from src.schema.contracts import DocumentChunk, KnowledgeRecord
from src.utils.helpers import compute_sha256, cosine_similarity, keyword_overlap_score
from src.utils.logger import get_logger

logger = get_logger(__name__)


class RedisKnowledgeStore:
    """Hybrid Vector + Keyword Store backed by Redis with automatic in-memory fallback."""

    _memory_fallback: dict[str, dict] = {}
    _thread_history_fallback: dict[str, tuple[float, list[dict[str, str]]]] = {}

    def __init__(self) -> None:
        self.settings = get_settings()
        self.llm_router = LLMRouter()
        self.embeddings = self.llm_router.get_embeddings()
        self.client: Optional[Any] = None
        self.redis_available = False
        self._next_reconnect_at = 0.0
        self._connect()

    def _connect(self) -> None:
        if redis is None:
            self.client = None
            self.redis_available = False
            self._next_reconnect_at = float("inf")
            return
        try:
            client = redis.Redis.from_url(
                self.settings.REDIS_URL,
                decode_responses=True,
                socket_connect_timeout=1.5,
                socket_timeout=1.5,
            )
            client.ping()
            self.client = client
            self.redis_available = True
            self._next_reconnect_at = 0.0
        except Exception as exc:
            self.client = None
            self.redis_available = False
            self._next_reconnect_at = time.monotonic() + 2.0
            logger.warning(f"Redis unavailable at {self.settings.REDIS_URL}; using in-memory store ({exc})")

    def _mark_unavailable(self) -> None:
        self.client = None
        self.redis_available = False
        self._next_reconnect_at = time.monotonic() + 2.0

    def ensure_connected(self) -> bool:
        if self.redis_available and self.client:
            return True
        if time.monotonic() < self._next_reconnect_at:
            return False
        self._connect()
        if not (self.redis_available and self.client):
            return False

        for key, payload in list(self._memory_fallback.items()):
            if key.startswith(f"{self.settings.REDIS_INDEX_NAME}:doc:"):
                try:
                    self.client.hset(key, mapping=payload)
                except Exception as exc:
                    logger.warning(f"Redis fallback synchronization failed: {exc}")
                    self._mark_unavailable()
                    return False
                self._memory_fallback.pop(key, None)
        for key, (expires_at, history) in list(self._thread_history_fallback.items()):
            ttl = int(expires_at - time.time())
            if ttl <= 0:
                self._thread_history_fallback.pop(key, None)
                continue
            try:
                self.client.setex(key, ttl, json.dumps(history, ensure_ascii=False))
            except Exception as exc:
                logger.warning(f"Redis conversation synchronization failed: {exc}")
                self._mark_unavailable()
                return False
            self._thread_history_fallback.pop(key, None)
        return True

    def _thread_history_key(self, thread_id: str) -> str:
        thread_hash = compute_sha256(thread_id)
        return f"{self.settings.REDIS_INDEX_NAME}:thread:{thread_hash}"

    def load_thread_history(self, thread_id: str) -> list[dict[str, str]]:
        key = self._thread_history_key(thread_id)
        if self.ensure_connected() and self.client:
            try:
                raw = self.client.get(key)
            except Exception as exc:
                logger.warning(f"Redis conversation read failed; using in-memory history: {exc}")
                self._mark_unavailable()
            else:
                if raw:
                    try:
                        history = json.loads(raw)
                    except (json.JSONDecodeError, TypeError) as exc:
                        logger.warning(f"Invalid Redis conversation history; ignoring it: {exc}")
                        return []
                    if isinstance(history, list) and all(
                        isinstance(item, dict)
                        and item.get("role") in ("user", "assistant")
                        and isinstance(item.get("content"), str)
                        for item in history
                    ):
                        return history
                    logger.warning("Invalid Redis conversation history shape; ignoring it")
                    return []

        fallback = self._thread_history_fallback.get(key)
        if fallback is None:
            return []
        expires_at, history = fallback
        if expires_at <= time.time():
            self._thread_history_fallback.pop(key, None)
            return []
        return list(history)

    def save_thread_history(self, thread_id: str, history: list[dict[str, str]]) -> None:
        key = self._thread_history_key(thread_id)
        retained = [
            {"role": item["role"], "content": item["content"]}
            for item in history
            if item.get("role") in ("user", "assistant") and isinstance(item.get("content"), str)
        ][-12:]
        ttl = self.settings.CACHE_TTL_SECONDS
        if self.ensure_connected() and self.client:
            try:
                self.client.setex(key, ttl, json.dumps(retained, ensure_ascii=False))
                self._thread_history_fallback.pop(key, None)
                return
            except Exception as exc:
                logger.warning(f"Redis conversation write failed; using in-memory history: {exc}")
                self._mark_unavailable()
        self._thread_history_fallback[key] = (time.time() + ttl, retained)

    def count(self) -> int:
        if self.ensure_connected() and self.client:
            try:
                keys = self.client.keys(f"{self.settings.REDIS_INDEX_NAME}:doc:*")
                memory_keys = {
                    key for key in self._memory_fallback
                    if key.startswith(f"{self.settings.REDIS_INDEX_NAME}:doc:")
                }
                return len(set(keys).union(memory_keys))
            except Exception as exc:
                logger.warning(f"Redis count failed; using in-memory store ({exc})")
                self._mark_unavailable()
        return sum(
            key.startswith(f"{self.settings.REDIS_INDEX_NAME}:doc:")
            for key in self._memory_fallback
        )

    def upsert_record(self, record: KnowledgeRecord) -> str:
        metadata = {
            "country": record.country,
            "domain": record.domain,
            "tags": record.tags,
            "source": record.source,
            "education_level": record.education_level,
            "updated_at": record.updated_at,
        }
        content_hash = compute_sha256(
            json.dumps(
                {"id": record.id, "title": record.title, "content": record.content, **metadata},
                sort_keys=True,
                ensure_ascii=False,
            )
        )
        doc_key = f"{self.settings.REDIS_INDEX_NAME}:doc:{record.id}"
        embed_text = f"{record.title}. {record.content} {' '.join(record.tags)}"
        vector = self.embeddings.embed_query(embed_text)

        payload = {
            "id": record.id,
            "title": record.title,
            "content": record.content,
            "domain": record.domain,
            "country": record.country,
            "education_level": record.education_level,
            "source": record.source,
            "tags": json.dumps(record.tags, ensure_ascii=False),
            "updated_at": record.updated_at,
            "content_hash": content_hash,
            "embedding": json.dumps(vector),
        }

        if self.ensure_connected() and self.client:
            try:
                existing_hash = self.client.hget(doc_key, "content_hash")
                if existing_hash == content_hash:
                    return doc_key
                self.client.hset(doc_key, mapping=payload)
                return doc_key
            except Exception as exc:
                logger.warning(f"Redis write failed, writing to memory fallback: {exc}")
                self._mark_unavailable()

        self._memory_fallback[doc_key] = payload
        return doc_key

    def _load_all_docs(self) -> list[dict]:
        if self.ensure_connected() and self.client:
            try:
                keys = self.client.keys(f"{self.settings.REDIS_INDEX_NAME}:doc:*")
                docs = []
                for k in keys:
                    data = self.client.hgetall(k)
                    if data:
                        docs.append(data)
                return docs
            except Exception as exc:
                logger.warning(f"Redis read failed, reading memory fallback: {exc}")
                self._mark_unavailable()
        redis_docs = list(docs) if self.redis_available and self.client else []
        by_key = {
            doc.get("id", str(index)): doc
            for index, doc in enumerate(redis_docs)
        }
        by_key.update(
            {
                payload.get("id", key): payload
                for key, payload in self._memory_fallback.items()
                if key.startswith(f"{self.settings.REDIS_INDEX_NAME}:doc:")
            }
        )
        return list(by_key.values())

    def hybrid_search(
        self,
        query: str,
        domain: Optional[str] = None,
        country: str = "global",
        top_k: int = 4,
    ) -> list[DocumentChunk]:
        """Combines dense cosine similarity with lexical keyword overlap and metadata filtering."""
        docs = self._load_all_docs()
        if not docs:
            return []

        query_vec = self.embeddings.embed_query(query)
        target_country = country.strip().lower()
        scored: list[DocumentChunk] = []

        for doc in docs:
            doc_country = doc.get("country", "global").lower()
            if target_country != "global" and doc_country not in (target_country, "global"):
                continue

            doc_domain = doc.get("domain", "general").lower()
            domain_boost = 0.08 if (domain and domain != "general" and doc_domain == domain) else 0.0

            try:
                doc_vec = json.loads(doc.get("embedding", "[]"))
            except json.JSONDecodeError:
                doc_vec = []

            vec_score = cosine_similarity(query_vec, doc_vec)
            searchable_text = f"{doc.get('title', '')} {doc.get('content', '')} {doc.get('tags', '')}"
            kw_score = keyword_overlap_score(query, searchable_text)

            # Hybrid fusion score
            hybrid_score = round(min(1.0, (vec_score * 0.55) + (kw_score * 0.45) + domain_boost), 4)

            scored.append(
                DocumentChunk(
                    chunk_id=doc.get("id", "unknown"),
                    title=doc.get("title", "Untitled"),
                    content=doc.get("content", ""),
                    source=doc.get("source", "Redis Knowledge Base"),
                    domain=doc_domain,
                    country=doc_country,
                    relevance_score=hybrid_score,
                    is_from_web=False,
                )
            )

        scored.sort(key=lambda d: d.relevance_score, reverse=True)
        return scored[:top_k]

    @classmethod
    def clear_memory_fallback(cls) -> None:
        cls._memory_fallback.clear()
        cls._thread_history_fallback.clear()
