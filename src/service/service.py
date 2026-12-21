import asyncio
import json
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from src.agents.orientation_agent import OrientationAgentGraph
from src.core.settings import get_settings
from src.guards.input_guard import InputGuard
from src.guards.output_guard import OutputGuard
from src.ingestion.ingest import ingest_directory
from src.memory.redis_store import RedisKnowledgeStore
from src.memory.semantic_cache import SemanticCache
from src.schema.schema import ChatRequest, ChatResponse, HealthResponse, SourceCitation
from src.utils.logger import get_logger

settings = get_settings()
logger = get_logger(__name__)

limiter = Limiter(key_func=get_remote_address, default_limits=[f"{settings.RATE_LIMIT_PER_MINUTE}/minute"])

# Shared production singletons
knowledge_store = RedisKnowledgeStore()
semantic_cache = SemanticCache(store=knowledge_store)
input_guard = InputGuard()
output_guard = OutputGuard()
agent_graph = OrientationAgentGraph(store=knowledge_store)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        f"Starting {settings.APP_NAME} v{settings.APP_VERSION} in {settings.APP_ENV} mode"
    )
    if knowledge_store.count() == 0:
        ingest_directory("data/knowledge_base", store=knowledge_store)
    yield
    logger.info("Shutting down Orientation Expert API")


app = FastAPI(
    title="Global Orientation Domain Expert API",
    version=settings.APP_VERSION,
    description="Production Corrective RAG Multi-Agent Service with Guardrails, Redis, Gemma & Meta Llama.",
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    knowledge_count = await asyncio.to_thread(knowledge_store.count)
    return HealthResponse(
        status="healthy",
        environment=settings.APP_ENV,
        version=settings.APP_VERSION,
        redis_connected=knowledge_store.redis_available,
        default_provider=settings.DEFAULT_PROVIDER,
        knowledge_base_count=knowledge_count,
    )


@app.post("/ingest")
async def trigger_ingestion() -> dict:
    stats = await asyncio.to_thread(ingest_directory, "data/knowledge_base", store=knowledge_store)
    total_docs = await asyncio.to_thread(knowledge_store.count)
    return {"status": "completed", "stats": stats, "total_docs": total_docs}


@app.post("/invoke", response_model=ChatResponse)
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def invoke_agent(request: Request, payload: ChatRequest) -> ChatResponse:
    start_time = time.perf_counter()

    # 1. Validate size and mask PII before intent classification.
    in_guard = input_guard.evaluate(payload.message)
    if not in_guard.is_allowed:
        latency = round((time.perf_counter() - start_time) * 1000, 2)
        return ChatResponse(
            reply=in_guard.blocked_reason or "Request blocked by Input Guard.",
            thread_id=payload.thread_id,
            domain="general",
            provider_used="guard:input-blocked",
            cache_hit=False,
            used_web_fallback=False,
            guard_metadata={
                "input_allowed": False,
                "detected_pii": in_guard.detected_pii,
            },
            sources=[],
            latency_ms=latency,
        )

    # 2. Classify intent before cache lookup so cache hits cannot bypass routing.
    requested_provider = (payload.provider or settings.DEFAULT_PROVIDER).strip().lower()
    thread_history = await asyncio.to_thread(
        knowledge_store.load_thread_history, payload.thread_id
    )
    route_decision, route_provider_used = await asyncio.to_thread(
        agent_graph.classify_route,
        in_guard.sanitized_text,
        payload.provider,
        thread_history,
    )
    if route_decision.intent == "orientation" and not thread_history:
        cached = await asyncio.to_thread(
            semantic_cache.lookup,
            in_guard.sanitized_text,
            country=payload.country,
            provider=requested_provider,
        )
        if cached:
            latency = round((time.perf_counter() - start_time) * 1000, 2)
            cached_resp = ChatResponse(**cached)
            cached_resp.cache_hit = True
            cached_resp.thread_id = payload.thread_id
            cached_resp.latency_ms = latency
            await asyncio.to_thread(
                knowledge_store.save_thread_history,
                payload.thread_id,
                [
                    {"role": "user", "content": in_guard.sanitized_text},
                    {"role": "assistant", "content": cached_resp.reply},
                ],
            )
            return cached_resp

    # 3. Execute LangGraph Corrective RAG Multi-Agent Workflow
    result_state = await asyncio.to_thread(
        agent_graph.run,
        sanitized_query=in_guard.sanitized_text,
        thread_id=payload.thread_id,
        country=payload.country,
        provider=payload.provider,
        route_decision=route_decision,
        route_provider_used=route_provider_used,
    )

    retrieved_docs = result_state.get("retrieved_docs", [])
    used_web = result_state.get("used_web_fallback", False)

    # 4. Output Guardrail Layer (Secret Scrubbing & Grounding/Hallucination Check)
    out_guard = output_guard.evaluate(
        response_text=result_state.get("final_reply", ""),
        sources=retrieved_docs,
        is_chitchat=result_state.get("intent") == "chitchat",
        used_web_fallback=used_web,
    )

    citations = [
        SourceCitation(
            title=doc.title,
            source=doc.source,
            score=doc.relevance_score,
            is_from_web=doc.is_from_web,
        )
        for doc in retrieved_docs
    ]

    latency = round((time.perf_counter() - start_time) * 1000, 2)
    response_obj = ChatResponse(
        reply=out_guard.final_response,
        thread_id=payload.thread_id,
        domain=result_state.get("domain", "general"),
        provider_used=result_state.get("provider_used", settings.DEFAULT_PROVIDER),
        cache_hit=False,
        used_web_fallback=used_web,
        guard_metadata={
            "input_allowed": True,
            "detected_pii": in_guard.detected_pii,
            "intent": result_state.get("intent"),
            "route_reason": result_state.get("route_reason"),
            "is_grounded": out_guard.is_grounded,
            "grounding_confidence": out_guard.confidence_score,
            "output_issues": out_guard.issues,
            "disclaimer_added": out_guard.disclaimer_added,
        },
        sources=citations,
        latency_ms=latency,
    )

    # 5. Store grounded non-chitchat answers in Semantic Cache
    if result_state.get("intent") == "orientation" and out_guard.is_grounded:
        await asyncio.to_thread(
            semantic_cache.store_response,
            query=in_guard.sanitized_text,
            country=payload.country,
            payload=response_obj.model_dump(),
            provider=requested_provider,
        )

    return response_obj


@app.post("/stream")
@limiter.limit(f"{settings.RATE_LIMIT_PER_MINUTE}/minute")
async def stream_agent(request: Request, payload: ChatRequest):
    """Server-Sent Events (SSE) endpoint streaming pipeline stages and tokens."""

    async def event_generator():
        yield f"data: {json.dumps({'event': 'status', 'step': 'input_guard'})}\n\n"
        res = await invoke_agent(request, payload)
        yield f"data: {json.dumps({'event': 'metadata', 'domain': res.domain, 'used_web_fallback': res.used_web_fallback, 'cache_hit': res.cache_hit})}\n\n"

        # Stream response in clean chunks
        words = res.reply.split(" ")
        for idx in range(0, len(words), 4):
            chunk = " ".join(words[idx : idx + 4]) + " "
            yield f"data: {json.dumps({'event': 'token', 'content': chunk})}\n\n"

        yield f"data: {json.dumps({'event': 'done', 'payload': res.model_dump()})}\n\n"

    return StreamingResponse(event_generator(), media_type="text/event-stream")
