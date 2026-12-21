import json
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from src.memory.redis_store import RedisKnowledgeStore
from src.schema.contracts import KnowledgeRecord
from src.utils.logger import get_logger

logger = get_logger(__name__)


def ingest_directory(
    data_dir: str = "data/knowledge_base",
    store: Optional[RedisKnowledgeStore] = None,
) -> dict[str, int]:
    """Validates JSON files against KnowledgeRecord Data Contracts and upserts into Redis."""
    target_store = store or RedisKnowledgeStore()
    base_path = Path(data_dir)
    stats = {"ingested": 0, "failed_validation": 0, "files_processed": 0}

    if not base_path.exists():
        logger.warning(f"Knowledge base directory not found: {base_path}")
        return stats

    for json_file in sorted(base_path.glob("*.json")):
        stats["files_processed"] += 1
        try:
            raw_items = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.error(f"Failed to parse JSON file {json_file}: {exc}")
            continue

        if not isinstance(raw_items, list):
            logger.error(f"Expected JSON array in {json_file}")
            continue

        for idx, item in enumerate(raw_items):
            try:
                contract_record = KnowledgeRecord(**item)
                target_store.upsert_record(contract_record)
                stats["ingested"] += 1
            except (ValidationError, TypeError) as ve:
                stats["failed_validation"] += 1
                logger.warning(
                    f"Data Contract violation in {json_file.name}[{idx}]: "
                    f"{ve.errors() if isinstance(ve, ValidationError) else ve}"
                )

    logger.info("Knowledge base ingestion completed", extra={"extra_data": stats})
    return stats
