import json
import subprocess
import sys

from src.core.llm import _clean_model_text
from src.ingestion.ingest import ingest_directory
from src.memory.redis_store import RedisKnowledgeStore
from src.memory.semantic_cache import SemanticCache
from src.schema.contracts import KnowledgeRecord


def test_ingestion_enforces_contracts_and_deduplicates(clean_memory_state):
    store: RedisKnowledgeStore = clean_memory_state
    initial_count = store.count()
    assert initial_count >= 5

    # Re-running ingestion must be idempotent
    ingest_directory("data/knowledge_base", store=store)
    assert store.count() == initial_count


def test_hybrid_search_filters_by_country(clean_memory_state):
    store: RedisKnowledgeStore = clean_memory_state
    results = store.hybrid_search("OFPPT CMC Big Data AI", domain="studies", country="morocco")
    assert len(results) > 0
    assert any("CMC" in r.title for r in results)
    assert all(r.country in ("morocco", "global") for r in results)


def test_knowledge_record_contract_normalizes_fields():
    rec = KnowledgeRecord(
        id="test-001",
        title="Test University Guide",
        content="Detailed admission criteria for international computer science students.",
        domain="studies",
        country="  MOROCCO ",
        source="Official Portal",
        tags=["  AI ", "Data"],
    )
    assert rec.country == "morocco"
    assert rec.tags == ["ai", "data"]


def test_metadata_only_updates_are_reingested(clean_memory_state):
    store: RedisKnowledgeStore = clean_memory_state
    record = KnowledgeRecord(
        id="metadata-test",
        title="A Metadata Update Guide",
        content="This record has enough content to satisfy the knowledge record contract.",
        domain="studies",
        country="morocco",
        source="First Source",
        tags=["first"],
    )
    store.upsert_record(record)
    old_hash = store._memory_fallback[
        f"{store.settings.REDIS_INDEX_NAME}:doc:{record.id}"
    ]["content_hash"]
    updated = record.model_copy(
        update={
            "country": "france",
            "domain": "career",
            "tags": ["updated"],
            "source": "Updated Source",
            "education_level": "Graduate",
            "updated_at": "2026-12-10",
        }
    )
    store.upsert_record(updated)
    stored = store._memory_fallback[f"{store.settings.REDIS_INDEX_NAME}:doc:{record.id}"]
    assert stored["content_hash"] != old_hash
    assert stored["country"] == "france"
    assert stored["source"] == "Updated Source"


def test_semantic_cache_is_scoped_to_provider(clean_memory_state):
    cache = SemanticCache(store=clean_memory_state)
    payload = {"reply": "cached"}
    cache.store_response("data engineer skills", "global", payload, provider="mock")
    assert cache.lookup("data engineer skills", "global", provider="mock") == payload
    assert cache.lookup("data engineer skills", "global", provider="google_gemma") is None


def test_ingestion_continues_after_non_dictionary_items(tmp_path, clean_memory_state):
    file_path = tmp_path / "records.json"
    file_path.write_text(
        json.dumps(
            [
                None,
                ["not", "an", "object"],
                {
                    "id": "valid-record",
                    "title": "Valid Ingestion Record",
                    "content": "This valid record contains enough text to pass the contract.",
                    "source": "Test",
                },
            ]
        ),
        encoding="utf-8",
    )
    stats = ingest_directory(str(tmp_path), store=clean_memory_state)
    assert stats["ingested"] == 1
    assert stats["failed_validation"] == 2


def test_deterministic_embeddings_match_across_processes():
    code = (
        "import json; from src.core.llm import DeterministicMockEmbeddings; "
        "print(json.dumps(DeterministicMockEmbeddings().embed_query('stable vector test')))"
    )
    first = subprocess.check_output([sys.executable, "-c", code], text=True)
    second = subprocess.check_output([sys.executable, "-c", code], text=True)
    assert json.loads(first) == json.loads(second)


def test_llm_output_removes_reasoning_and_keeps_final_answer():
    assert _clean_model_text("<think>private reasoning</think>Answer") == "Answer"
    assert _clean_model_text("<|channel|>analysis\nprivate\n<|channel|>final\nAnswer") == "Answer"


def test_redis_store_reconnects_and_syncs_fallback(clean_memory_state, monkeypatch):
    store: RedisKnowledgeStore = clean_memory_state

    class FakeRedis:
        def __init__(self):
            self.hashes = {}

        def hset(self, key, mapping):
            self.hashes[key] = dict(mapping)

        def keys(self, pattern):
            return list(self.hashes)

        def hgetall(self, key):
            return self.hashes.get(key, {})

        def ping(self):
            return True

    fake = FakeRedis()

    def reconnect():
        store.client = fake
        store.redis_available = True
        store._next_reconnect_at = 0.0

    store._mark_unavailable()
    store._next_reconnect_at = 0.0
    monkeypatch.setattr(store, "_connect", reconnect)
    assert store.count() >= 5
    assert store.redis_available is True
    assert fake.hashes
    assert not any(
        key.startswith(f"{store.settings.REDIS_INDEX_NAME}:doc:")
        for key in store._memory_fallback
    )
