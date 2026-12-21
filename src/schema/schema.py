from typing import Any, Optional
from uuid import uuid4

from pydantic import BaseModel, Field

from src.schema.contracts import DomainType, ModelProvider


class ChatRequest(BaseModel):
    """API Request payload aligned with agent-service-toolkit conventions."""

    message: str = Field(..., min_length=1, max_length=4000, description="Student or user query")
    thread_id: str = Field(default_factory=lambda: f"session-{uuid4().hex}", min_length=1, max_length=128)
    provider: Optional[ModelProvider] = Field(
        default=None,
        description="Override default LLM provider (google_gemma | meta_llama | mock)",
    )
    country: str = Field(default="global", description="Target country context (e.g., morocco, global)")
    stream: bool = Field(default=False, description="Enable SSE streaming response")


class SourceCitation(BaseModel):
    title: str
    source: str
    score: float
    is_from_web: bool


class ChatResponse(BaseModel):
    """Structured production response returned by /invoke."""

    reply: str
    thread_id: str
    domain: DomainType
    provider_used: str
    cache_hit: bool = False
    used_web_fallback: bool = False
    guard_metadata: dict[str, Any] = Field(default_factory=dict)
    sources: list[SourceCitation] = Field(default_factory=list)
    latency_ms: float


class HealthResponse(BaseModel):
    status: str
    environment: str
    version: str
    redis_connected: bool
    default_provider: str
    knowledge_base_count: int
