from datetime import datetime
from typing import Optional

import httpx

from src.core.settings import get_settings
from src.memory.redis_store import RedisKnowledgeStore
from src.schema.contracts import DocumentChunk
from src.utils.logger import get_logger

logger = get_logger(__name__)

SEARCH_TIMEOUT_SECONDS = 15


def retrieve_from_redis(
    query: str,
    domain: Optional[str] = None,
    country: str = "global",
    store: Optional[RedisKnowledgeStore] = None,
    top_k: int = 4,
) -> list[DocumentChunk]:
    """Searches Redis hybrid vector/keyword store for relevant orientation documents."""
    kb_store = store or RedisKnowledgeStore()
    return kb_store.hybrid_search(query=query, domain=domain, country=country, top_k=top_k)


def search_web_fallback(
    query: str,
    domain: str = "general",
    country: str = "global",
    fresh: bool = False,
) -> list[DocumentChunk]:
    """Executes live web search when Redis lacks sufficient or up-to-date orientation data."""
    settings = get_settings()
    current_year = datetime.now().year
    year_suffix = f" {current_year}" if fresh and str(current_year) not in query else ""
    enriched_query = (
        f"{query} {country if country != 'global' else ''} {domain} orientation{year_suffix}"
    ).strip()
    logger.info(
        "Triggering Web Search Fallback",
        extra={"extra_data": {"query": enriched_query, "fresh": fresh}},
    )

    # Option 1: Tavily if API key is configured
    if settings.TAVILY_API_KEY:
        try:
            tavily_payload = {
                "api_key": settings.TAVILY_API_KEY,
                "query": enriched_query,
                "max_results": 8,
            }
            if fresh:
                tavily_payload["time_range"] = "month"  # "day", "week", "month", "year"
            response = httpx.post(
                "https://api.tavily.com/search",
                json=tavily_payload,
                timeout=SEARCH_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            results = response.json().get("results", [])
            chunks = []
            for idx, item in enumerate(results or []):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"web-tavily-{idx}",
                        title=item.get("title", item.get("url", "Tavily Web Result")),
                        content=item.get("content", ""),
                        source=item.get("url", "Tavily Search"),
                        domain=domain,
                        country=country,
                        relevance_score=0.75,
                        is_from_web=True,
                    )
                )
            if chunks:
                return chunks
        except Exception as exc:
            logger.warning(f"Tavily search failed, falling back to DuckDuckGo: {exc}")

    # Option 2: DuckDuckGo Search (Zero API key required)
    try:
        from duckduckgo_search import DDGS

        chunks: list[DocumentChunk] = []
        with DDGS(timeout=SEARCH_TIMEOUT_SECONDS) as ddgs:
            results = list(
                ddgs.text(
                    enriched_query,
                    max_results=3,
                    timelimit="m" if fresh else None,  # "d", "w", "m", "y"
                )
            )
            for idx, r in enumerate(results):
                chunks.append(
                    DocumentChunk(
                        chunk_id=f"web-ddg-{idx}",
                        title=r.get("title", "Web Search Result"),
                        content=r.get("body", ""),
                        source=r.get("href", "DuckDuckGo Search"),
                        domain=domain,
                        country=country,
                        relevance_score=0.72,
                        is_from_web=True,
                    )
                )
        return chunks
    except Exception as exc:
        logger.warning(f"Web search fallback encountered network/rate issue: {exc}")
        return []
