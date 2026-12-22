"""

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
st.caption("Agentic Corrective RAG Advisor ")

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
        with st.status("Thinking...", expanded=True) as status:
            try:
                
                #st.write("🛡️ Checking input guardrails...")
                #st.write("⚡ Searching Redis knowledge base & semantic cache...")
                #st.write("🧠 Generating grounded response...")
                

                resp = httpx.post(
                    f"{API_BASE_URL}/invoke",
                    json={
                        "message": prompt,
                        "thread_id": st.session_state.thread_id,
                        "provider": provider,
                        "country": country,
                    },
                    timeout=240,
                )
                resp.raise_for_status()
                data = resp.json()

                status.update(
                    label=f"Done in {data['latency_ms']} ms",
                    state="complete",
                    expanded=False,
                )
            except Exception as exc:
                status.update(label="Request failed", state="error", expanded=True)
                st.error(f"Request failed: {exc}")
                st.stop()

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

"""



import html
import os
import time
import uuid
import httpx
import streamlit as st
import streamlit.components.v1 as components

API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")

st.set_page_config(
    page_title="Global Orientation Expert AI",
    page_icon="🧭",
    layout="wide",
)

# Animated "Working..." dots CSS + centered fixed header + clean borderless action bar icons
st.markdown(
    """
    <style>
    /* Animated Working... / Answering... dots */
    @keyframes dotPulse {
        0%, 20% { content: "."; }
        40% { content: ".."; }
        60%, 100% { content: "..."; }
    }
    .working-dots::after {
        content: "...";
        display: inline-block;
        width: 1.5em;
        text-align: left;
        animation: dotPulse 1.4s steps(1, end) infinite;
    }
    .status-line {
        font-size: 0.95rem;
        color: #b0b3b8;
        font-style: italic;
        padding: 4px 0;
    }

    /* Make Streamlit's default top bar transparent and non-blocking */
    header[data-testid="stHeader"] {
        background: transparent !important;
        pointer-events: none;
    }
    header[data-testid="stHeader"] * {
        pointer-events: auto;
    }

    /* Fixed top navigation bar */
    .sticky-header {
        position: fixed;
        top: 0;
        left: 0;
        right: 0;
        height: 64px;
        z-index: 998;
        background: rgba(14, 17, 23, 0.92);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        border-bottom: 1px solid rgba(255, 255, 255, 0.08);
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 12px;
        padding-left: 22rem;   /* clears the open sidebar */
        padding-right: 9rem;   /* clears the Deploy button */
        box-sizing: border-box;
    }
    .sticky-header-icon {
        font-size: 1.7rem;
        line-height: 1;
        display: flex;
        align-items: center;
        justify-content: center;
    }
    .sticky-header-text {
        display: flex;
        flex-direction: column;
        justify-content: center;
        align-items: center;
        text-align: center;
        line-height: 1.25;
    }
    .sticky-header-title {
        margin: 0;
        font-size: 1.1rem;
        font-weight: 700;
        color: #f9fafb;
        letter-spacing: -0.01em;
    }
    .sticky-header-subtitle {
        margin: 0;
        font-size: 0.78rem;
        font-weight: 400;
        color: #9ca3af;
    }

    /* Push chat content down below the fixed bar */
    .block-container {
        padding-top: 5.5rem !important;
    }
    /* Adjust when sidebar is collapsed */
    [data-testid="stSidebar"][aria-expanded="false"] ~ div .sticky-header {
        padding-left: 4.5rem;
    }

    /* Clean borderless action bar icons */
    div[data-testid="stHorizontalBlock"]:has(button[kind="tertiary"]) {
        gap: 0.25rem !important;
        margin-top: -0.35rem;
    }
    button[kind="tertiary"] {
        border: none !important;
        background: transparent !important;
        color: #9ca3af !important;
        padding: 2px 6px !important;
        min-height: 0 !important;
        height: 28px !important;
        font-size: 0.9rem !important;
    }
    button[kind="tertiary"]:hover {
        color: #f9fafb !important;
        background: rgba(255, 255, 255, 0.06) !important;
        border-radius: 6px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def create_conversation(name: str):
    conv_id = f"session-{uuid.uuid4().hex[:8]}"
    st.session_state.conversations[conv_id] = {
        "name": name.strip() or f"Chat {len(st.session_state.conversations) + 1}",
        "messages": [],
    }
    st.session_state.active_conv_id = conv_id


def copy_button(text: str, key: str):
    escaped = html.escape(text).replace("`", "\\`").replace("\n", "\\n")
    components.html(
        f"""
        <style>
            body {{ margin: 0; padding: 0; background: transparent; overflow: hidden; }}
            .icon-btn {{
                background: transparent;
                border: none;
                color: #9ca3af;
                cursor: pointer;
                padding: 4px 6px;
                border-radius: 6px;
                display: inline-flex;
                align-items: center;
                justify-content: center;
                height: 28px;
                width: 28px;
            }}
            .icon-btn:hover {{
                color: #f9fafb;
                background: rgba(255, 255, 255, 0.06);
            }}
        </style>
        <button id="copy-{key}" class="icon-btn" title="Copy">
            <svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <rect x="9" y="9" width="13" height="13" rx="2" ry="2"></rect>
                <path d="M5 15H4a2 2 0 0 1-2-2V4a2 2 0 0 1 2-2h9a2 2 0 0 1 2 2v1"></path>
            </svg>
        </button>
        <script>
        const btn = document.getElementById("copy-{key}");
        const copyIcon = btn.innerHTML;
        btn.addEventListener("click", () => {{
            navigator.clipboard.writeText(`{escaped}`).then(() => {{
                btn.innerHTML = `<svg width="15" height="15" viewBox="0 0 24 24" fill="none" stroke="#22c55e" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><polyline points="20 6 9 17 4 12"></polyline></svg>`;
                setTimeout(() => btn.innerHTML = copyIcon, 1200);
            }});
        }});
        </script>
        """,
        height=30,
    )


@st.dialog("New Conversation")
def new_conversation_dialog():
    name = st.text_input(
        "What do you want to name this conversation?",
        placeholder="e.g., AI Master's in Morocco",
    )
    if st.button("Create Chat", type="primary", use_container_width=True):
        create_conversation(name)
        st.rerun()


# Initialize session state
if "conversations" not in st.session_state:
    st.session_state.conversations = {}
    create_conversation("General Orientation")

if "active_conv_id" not in st.session_state:
    st.session_state.active_conv_id = next(iter(st.session_state.conversations))

if "pending_regen" not in st.session_state:
    st.session_state.pending_regen = None

if "feedback" not in st.session_state:
    st.session_state.feedback = {}

active_conv = st.session_state.conversations[st.session_state.active_conv_id]

# ---------------- SIDEBAR ----------------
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

    # New Conversation (+) replacing System Health
    if st.button("➕ New Conversation", use_container_width=True):
        new_conversation_dialog()

    st.caption("Conversations")
    for conv_id, conv_data in reversed(list(st.session_state.conversations.items())):
        is_active = conv_id == st.session_state.active_conv_id
        label = f"💬 {conv_data['name']}"
        if st.button(
            label,
            key=f"conv_{conv_id}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state.active_conv_id = conv_id
            st.rerun()

# ---------------- PINNED MAIN HEADER ----------------
st.markdown(
    """
    <div class="sticky-header">
        <div class="sticky-header-icon">🧭</div>
        <div class="sticky-header-text">
            <div class="sticky-header-title">Global Orientation Expert</div>
            <div class="sticky-header-subtitle">Agentic Corrective RAG Advisor</div>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


def get_public_web_sources(sources: list) -> list:
    """Keep only public web sources; never expose private Redis KB records."""
    return [src for src in (sources or []) if src.get("is_from_web")]


def render_action_bar(msg_idx: int, content: str, user_prompt: str | None):
    """Minimal, borderless action bar using crisp outline icons."""
    c_copy, c_regen, c_like, c_dislike, _ = st.columns([0.045, 0.045, 0.045, 0.045, 0.82])
    with c_copy:
        copy_button(content, key=f"{st.session_state.active_conv_id}_{msg_idx}")
    with c_regen:
        if st.button(
            "",
            icon=":material/refresh:",
            type="tertiary",
            key=f"regen_{st.session_state.active_conv_id}_{msg_idx}",
            help="Regenerate",
        ):
            if user_prompt:
                active_conv["messages"] = active_conv["messages"][:msg_idx]
                st.session_state.pending_regen = user_prompt
                st.rerun()
    fb_key = f"{st.session_state.active_conv_id}_{msg_idx}"
    with c_like:
        if st.button(
            "",
            icon=":material/thumb_up:",
            type="tertiary",
            key=f"like_{fb_key}",
            help="Helpful",
        ):
            st.session_state.feedback[fb_key] = "like"
    with c_dislike:
        if st.button(
            "",
            icon=":material/thumb_down:",
            type="tertiary",
            key=f"dislike_{fb_key}",
            help="Not helpful",
        ):
            st.session_state.feedback[fb_key] = "dislike"


def call_and_render(prompt: str):
    with st.chat_message("assistant"):
        status_placeholder = st.empty()
        answer_placeholder = st.empty()

        # Animated Working...
        status_placeholder.markdown(
            '<div class="status-line">Working<span class="working-dots"></span></div>',
            unsafe_allow_html=True,
        )

        try:
            resp = httpx.post(
                f"{API_BASE_URL}/invoke",
                json={
                    "message": prompt,
                    "thread_id": st.session_state.active_conv_id,
                    "provider": provider,
                    "country": country,
                },
                timeout=240,
            )
            resp.raise_for_status()
            data = resp.json()
        except Exception:
            status_placeholder.empty()
            st.info(
                "we're experiencing a little technical problem right now. "
                "Please bear with us and try again in a moment. We truly appreciate your patience! 💙"
            )
            return

        # Switch to Answering... while streaming text
        status_placeholder.markdown(
            '<div class="status-line">Answering<span class="working-dots"></span></div>',
            unsafe_allow_html=True,
        )

        reply = data.get("reply", "")
        streamed = ""
        for word in reply.split(" "):
            streamed += word + " "
            answer_placeholder.markdown(streamed)
            time.sleep(0.015)

        # Clear status completely once finished
        status_placeholder.empty()
        answer_placeholder.markdown(reply)

        web_sources = get_public_web_sources(data.get("sources", []))
        if web_sources:
            with st.expander("📚 Verified Sources & Citations", expanded=False):
                for src in web_sources:
                    st.markdown(f"- **{src['title']}** — `{src['source']}`")

        active_conv["messages"].append(
            {
                "role": "assistant",
                "content": reply,
                "sources": web_sources,
            }
        )

    st.rerun()


# ---------------- CHAT HISTORY ----------------
messages = active_conv["messages"]
for i, msg in enumerate(messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("📚 Verified Sources & Citations", expanded=False):
                for src in msg["sources"]:
                    st.markdown(f"- **{src['title']}** — `{src['source']}`")

    if msg["role"] == "assistant":
        prev_user = messages[i - 1]["content"] if i > 0 and messages[i - 1]["role"] == "user" else None
        render_action_bar(i, msg["content"], prev_user)

# ---------------- HANDLE REGENERATE ----------------
if st.session_state.pending_regen:
    regen_prompt = st.session_state.pending_regen
    st.session_state.pending_regen = None
    call_and_render(regen_prompt)

# ---------------- CHAT INPUT ----------------
if prompt := st.chat_input("Ask about universities, career roadmaps, or job market..."):
    active_conv["messages"].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    call_and_render(prompt)