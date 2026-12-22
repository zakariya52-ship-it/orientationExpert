from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator

DomainType = Literal["studies", "career", "job_market", "chitchat", "general"]
RouteIntent = Literal["chitchat", "orientation", "blocked", "injection"]
ModelProvider = Literal["google_gemma", "meta_llama", "mock"]


class RouteDecision(BaseModel):
    intent: Literal["orientation", "chitchat", "blocked", "injection"]
    domain: Optional[Literal["studies", "career", "job_market", "general"]] = None
    reason: str = ""
    requires_fresh_web: bool = Field(default=False)


class InputGuardResult(BaseModel):
    """Contract returned by the Input Guardrail layer before agent execution."""

    is_allowed: bool = Field(..., description="Whether the input passed basic validation")
    sanitized_text: str = Field(..., description="Prompt text after PII redaction")
    blocked_reason: Optional[str] = Field(default=None, description="Reason if blocked")
    detected_pii: list[str] = Field(default_factory=list, description="Categories of PII masked")


class KnowledgeRecord(BaseModel):
    """Strict Data Contract enforced during data ingestion into Redis."""

    id: str = Field(..., min_length=3, max_length=128)
    title: str = Field(..., min_length=3, max_length=300)
    content: str = Field(..., min_length=20, max_length=10000)
    domain: Literal["studies", "career", "job_market", "general"] = "general"
    country: str = Field(default="global", min_length=2, max_length=64)
    education_level: str = Field(default="All Levels", max_length=100)
    source: str = Field(..., min_length=2, max_length=256)
    tags: list[str] = Field(default_factory=list)
    updated_at: str = Field(default="2026-01-01")

    @field_validator("country")
    @classmethod
    def normalize_country(cls, v: str) -> str:
        return v.strip().lower()

    @field_validator("tags")
    @classmethod
    def normalize_tags(cls, v: list[str]) -> list[str]:
        return [t.strip().lower() for t in v if t.strip()]


class DocumentChunk(BaseModel):
    """Unified document contract returned by Redis hybrid search or Web Search Fallback."""

    chunk_id: str
    title: str
    content: str
    source: str
    domain: str = "general"
    country: str = "global"
    relevance_score: float = Field(ge=0.0, le=1.0)
    is_from_web: bool = False


class GraderDecision(BaseModel):
    """Corrective RAG grader decision determining whether Web Search Fallback is needed."""

    is_relevant: bool
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str


class OutputGuardResult(BaseModel):
    """Contract returned by Output Guardrail verifying grounding and secret hygiene."""

    is_grounded: bool
    confidence_score: float = Field(ge=0.0, le=1.0)
    final_response: str
    issues: list[str] = Field(default_factory=list)
    disclaimer_added: bool = False
