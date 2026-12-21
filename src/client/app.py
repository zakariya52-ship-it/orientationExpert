import os
import uuid
import httpx
import streamlit as st

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Global Orientation Expert AI",
    page_icon="🧭",
    layout="wide",
)

st.title("🧭 Global Orientation Domain Expert")
st.caption("Corrective RAG Multi-Agent Advisor • LangGraph • Redis Stack • Google Gemma & Meta Llama")

if "thread_id" not in st.session_state:
    st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("⚙️ Configuration")
    provider = st.selectbox(
        "Open-Source Model Provider",
        options=["google_gemma", "meta_llama", "mock"],
        format_func=lambda x: {
            "google_gemma": "Google Gemma (AI Studio)",
            "meta_llama": "Meta Llama (Ollama Local)",
            "mock": "Mock Senior Engine (Offline Test)",
        }[x],
    )
    country = st.selectbox(
        "Target Country Context",
        options=["global", "morocco", "france", "canada", "germany"],
        format_func=lambda c: c.capitalize(),
    )

    st.divider()
    st.subheader("🩺 System Health")
    try:
        health = httpx.get(f"{API_BASE_URL}/health", timeout=3.0).json()
        st.success(f"API: {health['status'].upper()} ({health['environment']})")
        redis_label = "Connected ✅" if health["redis_connected"] else "In-Memory Fallback ⚠️"
        st.write(f"**Redis:** {redis_label}")
        st.write(f"**Indexed Docs:** {health['knowledge_base_count']}")
    except Exception:
        st.error("API Unreachable. Start FastAPI on port 8000.")

    st.divider()
    if st.button("🗑️ New Conversation"):
        st.session_state.thread_id = f"session-{uuid.uuid4().hex[:8]}"
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg.get("meta"):
            st.caption(msg["meta"])
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("📚 Verified Sources & Citations"):
                for src in msg["sources"]:
                    origin = "🌐 Live Web" if src["is_from_web"] else "🗄️ Redis KB"
                    st.markdown(f"- **{src['title']}** ({origin}) — `{src['source']}` (Score: `{src['score']}`)")

if prompt := st.chat_input("welcome ready to answer  about universities, career roadmaps, or job market..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("Running Guardrails, Redis Hybrid Search & Corrective RAG..."):
            try:
                resp = httpx.post(
                    f"{API_BASE_URL}/invoke",
                    json={
                        "message": prompt,
                        "thread_id": st.session_state.thread_id,
                        "provider": provider,
                        "country": country,
                    },
                    timeout=240
                )
                resp.raise_for_status()
                data = resp.json()

                source_mode = "🌐 Web Fallback" if data["used_web_fallback"] else "🗄️ Redis KB"
                if data["cache_hit"]:
                    source_mode = "⚡ Semantic Cache"

                meta_line = (
                    f"**Domain:** `{data['domain']}` | "
                    f"**Source:** {source_mode} | "
                    f"**Model:** `{data['provider_used']}` | "
                    f"**Latency:** `{data['latency_ms']} ms`"
                )
                st.caption(meta_line)
                st.markdown(data["reply"])

                if data.get("sources"):
                    with st.expander("📚 Verified Sources & Citations"):
                        for src in data["sources"]:
                            origin = "🌐 Live Web" if src["is_from_web"] else "🗄️ Redis KB"
                            st.markdown(
                                f"- **{src['title']}** ({origin}) — `{src['source']}` (Score: `{src['score']}`)"
                            )

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": data["reply"],
                        "meta": meta_line,
                        "sources": data.get("sources", []),
                    }
                )
            except Exception as exc:
                st.error(f"Request failed: {exc}")
