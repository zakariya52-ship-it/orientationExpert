import argparse
import json

import uvicorn

from src.agents.orientation_agent import OrientationAgentGraph
from src.core.settings import get_settings
from src.guards.input_guard import InputGuard
from src.guards.output_guard import OutputGuard
from src.ingestion.ingest import ingest_directory
from src.memory.redis_store import RedisKnowledgeStore


def main() -> None:
    parser = argparse.ArgumentParser(description="Orientation Expert V2 CLI & Server")
    subparsers = parser.add_subparsers(dest="command", required=True)

    serve_parser = subparsers.add_parser("serve", help="Run the FastAPI server")
    serve_parser.add_argument("--host", default=None)
    serve_parser.add_argument("--port", type=int, default=None)
    serve_parser.add_argument("--reload", action="store_true")

    subparsers.add_parser("ingest", help="Validate and ingest knowledge base into Redis")

    chat_parser = subparsers.add_parser("chat", help="Run a single CLI query through the full pipeline")
    chat_parser.add_argument("query", type=str)
    chat_parser.add_argument("--country", default="global")
    chat_parser.add_argument("--provider", default=None)

    args = parser.parse_args()
    settings = get_settings()

    if args.command == "serve":
        uvicorn.run(
            "src.service.service:app",
            host=args.host or settings.API_HOST,
            port=args.port or settings.API_PORT,
            reload=args.reload,
        )
    elif args.command == "ingest":
        stats = ingest_directory("data/knowledge_base")
        print(json.dumps(stats, indent=2))
    elif args.command == "chat":
        store = RedisKnowledgeStore()
        if store.count() == 0:
            ingest_directory("data/knowledge_base", store=store)
        in_res = InputGuard().evaluate(args.query)
        if not in_res.is_allowed:
            print(f"[BLOCKED] {in_res.blocked_reason}")
            return
        agent = OrientationAgentGraph(store=store)
        state = agent.run(
            sanitized_query=in_res.sanitized_text,
            country=args.country,
            provider=args.provider,
            is_chitchat=in_res.is_chitchat,
        )
        out_res = OutputGuard().evaluate(
            response_text=state["final_reply"],
            sources=state.get("retrieved_docs", []),
            is_chitchat=in_res.is_chitchat,
            used_web_fallback=state.get("used_web_fallback", False),
        )
        print(f"Domain: {state['domain']} | Web Fallback: {state['used_web_fallback']}")
        print("-" * 60)
        print(out_res.final_response)


if __name__ == "__main__":
    main()
