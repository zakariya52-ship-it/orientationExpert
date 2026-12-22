from datetime import datetime
from unittest.mock import patch

from langchain_core.messages import AIMessage

from src.agents.orientation_agent import OrientationAgentGraph
from src.schema.contracts import DocumentChunk, RouteDecision


def test_graph_uses_redis_when_data_exists(clean_memory_state):
    agent = OrientationAgentGraph(store=clean_memory_state)
    state = agent.run(
        sanitized_query="What does CMC OFPPT AI and Big Data program cover in Morocco?",
        thread_id="t-redis-hit",
        country="morocco",
        provider="mock",
    )
    assert state["domain"] == "studies"
    assert state["used_web_fallback"] is False
    assert len(state["retrieved_docs"]) > 0
    assert "OFPPT" in state["final_reply"] or "CMC" in state["final_reply"]


def test_graph_triggers_web_fallback_when_redis_has_no_match(clean_memory_state):
    agent = OrientationAgentGraph(store=clean_memory_state)
    mock_web_docs = [
        DocumentChunk(
            chunk_id="web-1",
            title="ETH Zurich 2026 Excellence Scholarship",
            content="ETH Zurich Excellence Scholarship & Opportunity Programme deadline is November 30, 2026.",
            source="https://ethz.ch/scholarships",
            domain="studies",
            country="global",
            relevance_score=0.80,
            is_from_web=True,
        )
    ]
    with patch("src.agents.orientation_agent.search_web_fallback", return_value=mock_web_docs) as mock_search:
        state = agent.run(
            sanitized_query="What is the 2026 deadline for ETH Zurich Excellence Scholarship?",
            thread_id="t-web-fallback",
            country="global",
            provider="mock",
        )
        mock_search.assert_called_once()
        assert state["used_web_fallback"] is True
        assert "ETH Zurich" in state["final_reply"].replace("\u202f", " ").replace("\u00a0", " ")


def test_graph_routes_chitchat_to_llm_without_rag(clean_memory_state):
    agent = OrientationAgentGraph(store=clean_memory_state)
    with (
        patch.object(
            agent,
            "classify_route",
            return_value=(RouteDecision(intent="chitchat"), "mock:router"),
        ),
        patch("src.agents.orientation_agent.retrieve_from_redis", side_effect=AssertionError),
        patch("src.agents.orientation_agent.search_web_fallback", side_effect=AssertionError),
        patch.object(
            agent.llm_router,
            "invoke_with_failover",
            return_value=(AIMessage(content="Hello!"), "mock:chat"),
        ) as invoke,
    ):
        state = agent.run(
            sanitized_query="Salam",
            thread_id="t-chitchat",
            provider="mock",
        )
    assert state["intent"] == "chitchat"
    assert state["domain"] == "chitchat"
    assert state["used_web_fallback"] is False
    assert state["retrieved_docs"] == []
    assert state["final_reply"] == "Hello!"
    system_message = invoke.call_args.args[0][0]
    assert "Zakaria Es-sakhi" in system_message.content
    assert datetime.now().astimezone().strftime("%Y") in system_message.content


def test_graph_routes_all_orientation_domains(clean_memory_state):
    agent = OrientationAgentGraph(store=clean_memory_state)
    for domain in ("studies", "career", "job_market", "general"):
        with (
            patch.object(
                agent,
                "classify_route",
                return_value=(
                    RouteDecision(intent="orientation", domain=domain),
                    "mock:router",
                ),
            ),
            patch("src.agents.orientation_agent.retrieve_from_redis", return_value=[]) as retrieve,
            patch("src.agents.orientation_agent.search_web_fallback", return_value=[]),
            patch.object(
                agent.llm_router,
                "invoke_with_failover",
                return_value=(AIMessage(content="Guidance"), "mock:advisor"),
            ),
        ):
            state = agent.run(
                sanitized_query=f"Question for {domain}",
                thread_id=f"domain-{domain}",
                provider="mock",
            )
        assert state["intent"] == "orientation"
        assert state["domain"] == domain
        assert retrieve.call_args.kwargs["domain"] == domain


def test_graph_routes_blocked_and_injection_to_refusal(clean_memory_state):
    agent = OrientationAgentGraph(store=clean_memory_state)
    for intent, expected_provider in (
        ("blocked", "guard:input-blocked"),
        ("injection", "guard:injection-blocked"),
    ):
        with (
            patch.object(
                agent,
                "classify_route",
                return_value=(RouteDecision(intent=intent), "mock:router"),
            ),
            patch("src.agents.orientation_agent.retrieve_from_redis", side_effect=AssertionError),
            patch("src.agents.orientation_agent.search_web_fallback", side_effect=AssertionError),
        ):
            state = agent.run(
                sanitized_query="test request",
                thread_id=f"refusal-{intent}",
                provider="mock",
            )
        assert state["intent"] == intent
        assert state["provider_used"] == expected_provider
        assert state["retrieved_docs"] == []


def test_router_fails_closed_when_structured_output_fails(clean_memory_state):
    agent = OrientationAgentGraph(store=clean_memory_state)

    class BrokenStructuredModel:
        def invoke(self, messages):
            raise ValueError("invalid structured response")

    class BrokenChatModel:
        def with_structured_output(self, schema):
            return BrokenStructuredModel()

    with patch.object(
        agent.llm_router,
        "get_chat_model",
        return_value=(BrokenChatModel(), "mock:broken"),
    ):
        decision, provider_used = agent.classify_route("some question", provider="mock")

    assert decision.intent == "blocked"
    assert decision.reason
    assert provider_used == "mock:broken:classification-fallback"


def test_thread_history_is_shared_between_agent_instances(clean_memory_state):
    agent = OrientationAgentGraph(store=clean_memory_state)
    thread_id = "history-check"
    assert agent.has_thread_history(thread_id) is False
    agent.run(
        sanitized_query="Salam",
        thread_id=thread_id,
        provider="mock",
    )
    assert OrientationAgentGraph(store=clean_memory_state).has_thread_history(thread_id) is True
