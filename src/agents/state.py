from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

from src.schema.contracts import DocumentChunk, DomainType, RouteDecision, RouteIntent


class OrientationAgentState(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]
    sanitized_query: str
    country: str
    provider: str
    provider_used: str
    intent: RouteIntent
    domain: DomainType
    route_reason: str
    route_decision: RouteDecision | None
    retrieved_docs: list[DocumentChunk]
    needs_web_search: bool
    used_web_fallback: bool
    final_reply: str
    guard_metadata: dict[str, Any]
    requires_fresh_web: bool
