from datetime import datetime
from typing import Optional

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.graph import END, StateGraph

from src.agents.state import OrientationAgentState
from src.agents.tools import retrieve_from_redis, search_web_fallback
from src.core.llm import LLMRouter
from src.core.settings import get_settings
from src.memory.redis_store import RedisKnowledgeStore
from src.prompts.agent_prompts import GRADER_EVALUATION_PROMPT, ROUTER_CLASSIFICATION_PROMPT
from src.prompts.system_prompts import (
    CHITCHAT_SYSTEM_PROMPT,
    ORIENTATION_ADVISOR_SYSTEM_PROMPT,
)
from src.schema.contracts import RouteDecision
from src.utils.logger import get_logger

logger = get_logger(__name__)


class OrientationAgentGraph:
    """Corrective RAG Multi-Agent LangGraph for Global Orientation."""

    def __init__(self, store: Optional[RedisKnowledgeStore] = None) -> None:
        self.settings = get_settings()
        self.llm_router = LLMRouter()
        self.store = store or RedisKnowledgeStore()
        self.graph = self._build_graph()

    def _router_node(self, state: OrientationAgentState) -> dict:
        decision = state.get("route_decision")
        if decision is None:
            history = [
                {"role": "user" if isinstance(message, HumanMessage) else "assistant",
                 "content": str(message.content)}
                for message in state.get("messages", [])[:-1]
                if isinstance(message, (HumanMessage, AIMessage))
            ]
            decision, used = self.classify_route(
                state["sanitized_query"], state.get("provider"), history
            )
        else:
            used = state.get("provider_used") or "structured-router"

        domain = decision.domain if decision.intent == "orientation" else None
        if decision.intent == "orientation" and domain is None:
            domain = "general"
        return {
            "intent": decision.intent,
            "domain": domain or ("chitchat" if decision.intent == "chitchat" else "general"),
            "route_reason": decision.reason,
            "route_decision": decision,
            "requires_fresh_web": decision.requires_fresh_web if decision.intent == "orientation" else False,
            "provider_used": used,
        }
    def classify_route(
        self,
        query: str,
        provider: Optional[str] = None,
        history: Optional[list[dict[str, str]]] = None,
    ) -> tuple[RouteDecision, str]:
        """Classify every request with Groq fast-router; fail closed on error."""
        recent_history = (history or [])[-6:]
        history_text = "\n".join(
            f"{item['role']}: {item['content']}" for item in recent_history
        ) or "(none)"
        prompt = ROUTER_CLASSIFICATION_PROMPT.format(history=history_text, query=query)
        used = provider or self.settings.DEFAULT_PROVIDER
        try:
            if (provider or "").strip().lower() == "mock":
                model, used = self.llm_router.get_chat_model(provider="mock")
            else:
                model, used = self.llm_router.get_router_model()
            structured_model = model.with_structured_output(RouteDecision)
            raw_decision = structured_model.invoke([HumanMessage(content=prompt)])
            decision = RouteDecision.model_validate(raw_decision)
            if decision.intent == "orientation" and decision.domain is None:
                decision = decision.model_copy(update={"domain": "general"})
            return decision, used
        except Exception as exc:
            logger.error("Structured route classification failed: %s", exc)
            return (
                RouteDecision(
                    intent="blocked",
                    domain=None,
                    requires_fresh_web=False,
                    reason=f"Structured route classification failed ({exc}); failing closed.",
                ),
                f"{used}:classification-fallback",
            )

    def _chitchat_node(self, state: OrientationAgentState) -> dict:
        current_datetime = datetime.now().astimezone().isoformat(timespec="seconds")
        system_prompt = CHITCHAT_SYSTEM_PROMPT.format(
            creator="Zakaria Es-sakhi",
            current_datetime=current_datetime,
        )
        history = state.get("messages", [])[-7:]
        response, used = self.llm_router.invoke_with_failover(
            [SystemMessage(content=system_prompt), *history],
            provider=state.get("provider"),
        )
        reply = str(response.content).strip()
        return {
            "final_reply": reply,
            "provider_used": used,
            "retrieved_docs": [],
            "needs_web_search": False,
            "used_web_fallback": False,
            "messages": [AIMessage(content=reply)],
        }

    def _refusal_node(self, state: OrientationAgentState) -> dict:
        intent = state["intent"]
        if intent == "injection":
            logger.warning("Request classified as prompt injection")
            provider_used = "guard:injection-blocked"
            reply = (
                "I can’t help override instructions or disclose hidden prompts. "
                "I can help with studies, careers, skills, or the job market."
            )
        else:
            provider_used = "guard:input-blocked"
            reply = (
                "I’m focused on academic orientation, careers, skills, and the job market. "
                "Could I help with one of those topics instead?"
            )
        return {
            "final_reply": reply,
            "provider_used": provider_used,
            "retrieved_docs": [],
            "needs_web_search": False,
            "used_web_fallback": False,
            "messages": [AIMessage(content=reply)],
        }

    def _retrieve_node(self, state: OrientationAgentState) -> dict:
        docs = retrieve_from_redis(
            query=state["sanitized_query"],
            domain=state.get("domain"),
            country=state.get("country", "global"),
            store=self.store,
            top_k=4,
        )
        return {"retrieved_docs": docs}

    def _grade_documents_node(self, state: OrientationAgentState) -> dict:
        docs = state.get("retrieved_docs", [])
        if not docs:
            return {"needs_web_search": True}

        top_score = max(d.relevance_score for d in docs)
        if top_score < self.settings.SIMILARITY_THRESHOLD:
            logger.info(
                "Top Redis doc below similarity threshold; routing to web fallback",
                extra={"extra_data": {"top_score": top_score, "threshold": self.settings.SIMILARITY_THRESHOLD}},
            )
            return {"needs_web_search": True}

        # Filter to docs above threshold
        strong_docs = [d for d in docs if d.relevance_score >= self.settings.SIMILARITY_THRESHOLD]
        context_preview = "\n".join(f"- {d.title}: {d.content[:300]}" for d in strong_docs)
        grader_prompt = GRADER_EVALUATION_PROMPT.format(
            query=state["sanitized_query"], context=context_preview
        )
        verdict_msg, _ = self.llm_router.invoke_with_failover(
            [HumanMessage(content=grader_prompt)], provider=state.get("provider")
        )
        verdict = str(verdict_msg.content).strip().upper()
        needs_web = "NO" in verdict and "YES" not in verdict
        return {"retrieved_docs": strong_docs, "needs_web_search": needs_web}

    def _web_fallback_node(self, state: OrientationAgentState) -> dict:
        web_docs = search_web_fallback(
            query=state["sanitized_query"],
            domain=state.get("domain", "general"),
            country=state.get("country", "global"),
            fresh=state.get("requires_fresh_web", False),
        )
        existing_docs = state.get("retrieved_docs", [])
        combined_docs = web_docs if web_docs else existing_docs
        return {
            "retrieved_docs": combined_docs,
            "used_web_fallback": bool(web_docs),
        }

    def _advisor_node(self, state: OrientationAgentState) -> dict:
        docs = state.get("retrieved_docs", [])
        context_blocks = [
            f"[{idx + 1}] {d.title} (Source: {d.source}): {d.content}" for idx, d in enumerate(docs)
        ]
        formatted_context = "\n".join(context_blocks) if context_blocks else "No specific records found."

        sys_prompt = ORIENTATION_ADVISOR_SYSTEM_PROMPT.format(
            domain=state.get("domain", "general"),
            country=state.get("country", "global"),
        )
        # Keep recent conversation history from checkpointer for multi-turn memory
        history = state.get("messages", [])[-6:]
        user_turn = HumanMessage(
            content=f"QUESTION: {state['sanitized_query']}\n\nCONTEXT:\n{formatted_context}"
        )
        prior_history = history[:-1]
        prompt_messages = [SystemMessage(content=sys_prompt)] + prior_history + [user_turn]

        response, used = self.llm_router.invoke_with_failover(
            prompt_messages, provider=state.get("provider")
        )
        reply = str(response.content).strip()
        return {
            "final_reply": reply,
            "provider_used": used,
            "messages": [AIMessage(content=reply)],
        }

    def _route_after_router(self, state: OrientationAgentState) -> str:
        return {
            "chitchat": "chitchat",
            "blocked": "refusal",
            "injection": "refusal",
            "orientation": "retrieve",
        }[state["intent"]]

    def _route_after_grader(self, state: OrientationAgentState) -> str:
        return "web_fallback" if state.get("needs_web_search") else "advisor"

    def _build_graph(self):
        builder = StateGraph(OrientationAgentState)
        builder.add_node("router", self._router_node)
        builder.add_node("chitchat", self._chitchat_node)
        builder.add_node("refusal", self._refusal_node)
        builder.add_node("retrieve", self._retrieve_node)
        builder.add_node("grade_documents", self._grade_documents_node)
        builder.add_node("web_fallback", self._web_fallback_node)
        builder.add_node("advisor", self._advisor_node)

        builder.set_entry_point("router")
        builder.add_conditional_edges("router", self._route_after_router)
        builder.add_edge("chitchat", END)
        builder.add_edge("refusal", END)
        builder.add_edge("retrieve", "grade_documents")
        builder.add_conditional_edges("grade_documents", self._route_after_grader)
        builder.add_edge("web_fallback", "advisor")
        builder.add_edge("advisor", END)

        return builder.compile()

    def run(
        self,
        sanitized_query: str,
        thread_id: str = "default-session",
        country: str = "global",
        provider: Optional[str] = None,
        route_decision: Optional[RouteDecision] = None,
        route_provider_used: Optional[str] = None,
    ) -> OrientationAgentState:
        prior_messages = [
            HumanMessage(content=item["content"])
            if item["role"] == "user"
            else AIMessage(content=item["content"])
            for item in self.store.load_thread_history(thread_id)
        ]
        initial_state: OrientationAgentState = {
            "messages": prior_messages + [HumanMessage(content=sanitized_query)],
            "sanitized_query": sanitized_query,
            "country": country,
            "provider": provider or self.settings.DEFAULT_PROVIDER,
            "provider_used": route_provider_used or "",
            "intent": "orientation",
            "domain": "general",
            "route_reason": "",
            "route_decision": route_decision,
            "retrieved_docs": [],
            "needs_web_search": False,
            "used_web_fallback": False,
            "final_reply": "",
            "guard_metadata": {},
        }
        result = self.graph.invoke(initial_state)
        history = [
            {
                "role": "user" if isinstance(message, HumanMessage) else "assistant",
                "content": str(message.content),
            }
            for message in result.get("messages", [])
            if isinstance(message, (HumanMessage, AIMessage))
        ]
        self.store.save_thread_history(thread_id, history)
        return result

    def has_thread_history(self, thread_id: str) -> bool:
        """Return whether this thread already has shared conversation messages."""
        return bool(self.store.load_thread_history(thread_id))
