# 🧭 Global Orientation Domain Expert (`orientation-expert-v2`)

A production-grade **Corrective RAG (CRAG) Multi-Agent System** built on top of the `agent-service-toolkit` architecture (`LangGraph + FastAPI + Streamlit`), engineered with **Input/Output Guardrails**, **Redis Stack Hybrid Search & Semantic Caching**, **Data Contracts**, and **Open-Source Model Routing** (**Google Gemma** via Google AI Studio + **Meta Llama** via Ollama with automatic failover).

---

## 🏗️ Production Architecture

```text
User (Streamlit / API)
  │
  ▼
FastAPI Gateway (Rate Limiting + SSE Streaming)
  │
  ▼
Input Guardrails (Prompt Injection Defense • PII Redaction • Chitchat Fast-Path • Topic Scope)
  │
  ▼
Redis Semantic Cache (Cosine Similarity >= 0.92 -> Instant Response)
  │
  ▼
LangGraph Corrective RAG Agent
  ├── Router Node (studies | career | job_market | general | chitchat)
  ├── Hybrid Redis Search (Dense Vector + Keyword Fusion + Country Metadata Filter)
  ├── Corrective Document Grader (Evaluates context relevance)
  │     └── [If Missing/Outdated] ──► Web Search Fallback (DuckDuckGo / Tavily)
  └── Advisor Synthesis Node (Google Gemma -> Meta Llama Automatic Failover)
  │
  ▼
Output Guardrails (API Secret Scrubbing • Grounding & Hallucination Verification)
```

---

## 🚀 Quickstart

### 1. Local Development (Zero API Key Required via `mock` or Local `Ollama`)
```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements-dev.txt

# Run automated test suite
pytest -v

# Start FastAPI backend
python main.py serve --reload

# Start Streamlit UI (in a second terminal)
streamlit run src/client/app.py
```

### 2. Full Stack with Docker Compose

Create the environment file expected by Compose before starting the stack. For development, copy `.env.example` to `.env`; for production, copy it to `.env.production` and replace the example values with production secrets. Do not commit either environment file.

```bash
# Development
cp .env.example .env
# Development (Redis Stack + FastAPI + Streamlit)
docker compose up --build

# Production (configure .env.production first)
cp .env.example .env.production
APP_ENV=production docker compose -f docker-compose.prod.yml up -d --build
```
