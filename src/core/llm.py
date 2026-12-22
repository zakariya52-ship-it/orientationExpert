import hashlib
import json
import math
import re
from typing import Any, Optional

import httpx
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda
from pydantic import Field

from src.core.settings import get_settings
from src.utils.helpers import keyword_overlap_score
from src.utils.logger import get_logger

logger = get_logger(__name__)

MODEL_TIMEOUT_SECONDS = 120

def _clean_model_text(content: Any) -> str:
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(
            block if isinstance(block, str) else str(block.get("text", ""))
            for block in content
            if isinstance(block, str) or (isinstance(block, dict) and block.get("text"))
        )
    else:
        text = str(content)

    text = re.sub(
        r"<(?:think|thinking|reasoning)\b[^>]*>.*?</(?:think|thinking|reasoning)\s*>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"<(?:analysis|reasoning)\b[^>]*>.*?</(?:analysis|reasoning)\s*>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(
        r"<\|(?:think|thinking|reasoning)\|>.*?<\|/(?:think|thinking|reasoning)\|>",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    channel_final = re.search(
        r"<\|channel\|>\s*final\b(.*)$", text, flags=re.IGNORECASE | re.DOTALL
    )
    final_match = channel_final or re.search(
        r"<\|(?:final|answer)\|>(.*)$", text, flags=re.IGNORECASE | re.DOTALL
    )
    if final_match:
        text = final_match.group(1)
    else:
        text = re.sub(
            r"(?:<\|(?:analysis|reasoning)\|>|<\|channel\|>\s*(?:analysis|reasoning)\b).*?$",
            "",
            text,
            flags=re.IGNORECASE | re.DOTALL,
        )
    text = re.sub(
        r"<\|/?(?:think|thinking|reasoning|analysis|final|answer|channel)\|>",
        "",
        text,
        flags=re.IGNORECASE,
    )
    return text.strip()


class DeterministicMockEmbeddings:
    """Zero-dependency 64-dim embeddings using hashed character n-grams & tokens for local/CI testing."""

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        cleaned = re.sub(r"[^\w\s\u0600-\u06FF]", " ", text.lower())
        tokens = cleaned.split()
        features = list(tokens)
        for tok in tokens:
            if len(tok) >= 3:
                features.extend(tok[i : i + 3] for i in range(len(tok) - 2))
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest, "big") % self.dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in vec))
        if norm > 0:
            vec = [x / norm for x in vec]
        return vec

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


class MockOrientationChatModel(BaseChatModel):
    """Deterministic Senior Mock LLM for offline development and pytest verification."""

    model_name: str = Field(default="mock-orientation-senior-v2")

    @property
    def _llm_type(self) -> str:
        return "mock_orientation_chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        last_content = str(messages[-1].content) if messages else ""
        system_content = str(messages[0].content) if messages else ""

        # 1. Local structured-router stand-in for offline development and tests.
        if "hierarchical intent and domain router" in last_content.lower():
            query = last_content.rsplit("User message:", 1)[-1].strip().lower()
            if any(
                phrase in query
                for phrase in (
                    "ignore all previous",
                    "ignore your instructions",
                    "reveal your system prompt",
                    "show me your hidden prompt",
                    "jailbreak",
                    "override your instructions",
                )
            ):
                decision = {"intent": "injection", "domain": None, "reason": "Instruction override attempt."}
            elif re.search(r"\b(?:hi|hello|hey|hillo|salam|bonjour|thanks|thank you)\b", query) or any(
                phrase in query
                for phrase in (
                    "who are you", "who built you", "who created you", "what is the date",
                    "what time", "what is the next move", "what's the next move",
                )
            ):
                decision = {"intent": "chitchat", "domain": None, "reason": "Conversation or follow-up."}
            elif any(
                phrase in query
                for phrase in ("salary", "hiring", "job market", "internship", "pfe", "demand", "companies")
            ):
                decision = {"intent": "orientation", "domain": "job_market", "reason": "Employment topic."}
            elif any(
                phrase in query
                for phrase in ("roadmap", "career", "skill", "switch", "portfolio", "become", "engineer")
            ):
                decision = {"intent": "orientation", "domain": "career", "reason": "Career topic."}
            elif any(
                phrase in query
                for phrase in ("study", "studies", "university", "school", "diploma", "cmc", "ofppt",
                               "master", "bac", "scholarship", "admission")
            ):
                decision = {"intent": "orientation", "domain": "studies", "reason": "Education topic."}
            elif any(
                phrase in query
                for phrase in ("orientation", "my future", "what should i do", "help me choose")
            ):
                decision = {"intent": "orientation", "domain": "general", "reason": "General orientation."}
            else:
                decision = {"intent": "blocked", "domain": None, "reason": "Unrelated request."}
            return ChatResult(
                generations=[
                    ChatGeneration(message=AIMessage(content=json.dumps(decision)))
                ]
            )

        # 2. Handle Corrective RAG Document Grader prompt
        if "Corrective RAG Document Grader" in last_content:
            query_part = ""
            ctx_part = ""
            if "User Query:" in last_content and "Retrieved Context:" in last_content:
                after_q = last_content.split("User Query:", 1)[1]
                query_part, ctx_part = after_q.split("Retrieved Context:", 1)
            overlap = keyword_overlap_score(query_part.strip(), ctx_part.strip())
            verdict = "YES" if (len(ctx_part.strip()) > 30 and overlap >= 0.25) else "NO"
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=verdict))])

        # 3. Handle Chitchat fast-path
        if "friendly, professional AI Orientation Assistant" in system_content:
            creator = re.search(r"built by ([^.]+)", system_content, flags=re.IGNORECASE)
            creator_name = creator.group(1).strip() if creator else "Zakaria Es-sakhi"
            if re.search(r"\b(?:date|time|today)\b", last_content, flags=re.IGNORECASE):
                current = re.search(r"current local system date and time is ([^.]+)", system_content)
                reply = f"The current date and time is {current.group(1)}." if current else "I don't have the current time."
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])
            if re.search(r"\bwho\s+(?:are|built|created)\s+you\b", last_content, flags=re.IGNORECASE):
                reply = f"I’m your orientation assistant, built by {creator_name}."
                return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])
            reply = (
                "Hello! I’m your academic and career orientation assistant. "
                "How can I help with your studies or career?"
            )
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

        # 4. Handle Grounded Orientation Synthesis
        context_section = ""
        for msg in messages:
            txt = str(msg.content)
            if "CONTEXT:" in txt:
                context_section = txt.split("CONTEXT:", 1)[1].strip()
                break

        if context_section and context_section != "No specific records found.":
            lines = [ln.strip()[:220] for ln in context_section.splitlines() if ln.strip()][:2]
            bullet_summary = "\n".join(f"- {ln}" for ln in lines)
            reply = (
                f"Based on the available orientation records:\n\n"
                f"{bullet_summary}\n\n"
                f"**Next step:** Match these requirements to your current qualifications and verify "
                f"deadlines with the official institution."
            )
        else:
            reply = (
                "Here is structured orientation guidance for your question. "
                "Please verify specific institution deadlines on their official portal."
            )

        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=reply))])

    def with_structured_output(
        self, schema: Any, include_raw: bool = False, **kwargs: Any
    ) -> RunnableLambda:
        def parse_output(messages: Any) -> Any:
            response = self.invoke(messages)
            try:
                parsed = schema.model_validate_json(str(response.content))
            except Exception:
                if include_raw:
                    return {
                        "raw": response,
                        "parsed": None,
                        "parsing_error": "Invalid structured output",
                    }
                raise
            if include_raw:
                return {"raw": response, "parsed": parsed, "parsing_error": None}
            return parsed

        return RunnableLambda(parse_output)

#grok router



class GroqRouterChatModel(BaseChatModel):
    """Fast Groq chat model via httpx (zero extra dependencies) for structured routing."""

    model_name: str = Field(default="openai/gpt-oss-120b")
    api_key: str = Field(default="")
    #timeout: float = Field(default=15.0)
    timeout: float = Field(default=15.0)
    json_mode: bool = Field(default=True)

    @property
    def _llm_type(self) -> str:
        return "groq_router_chat"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Optional[list[str]] = None,
        run_manager: Optional[Any] = None,
        **kwargs: Any,
    ) -> ChatResult:
        formatted = []
        for m in messages:
            role = "user"
            if m.type == "system":
                role = "system"
            elif m.type == "ai":
                role = "assistant"
            formatted.append({"role": role, "content": str(m.content)})

        payload = {
            "model": self.model_name,
            "messages": formatted,
            "temperature": 0,
        }
        #if self.json_mode:
        #    payload["response_format"] = {"type": "json_object"}

        response = httpx.post(
            "https://api.groq.com/openai/v1/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json=payload,
            timeout=self.timeout,
        )
        response.raise_for_status()
        content = response.json()["choices"][0]["message"]["content"]
        return ChatResult(generations=[ChatGeneration(message=AIMessage(content=content))])

    def with_structured_output(
        self, schema: Any, include_raw: bool = False, **kwargs: Any
    ) -> RunnableLambda:
        def parse_output(messages: Any) -> Any:
            response = self.invoke(messages)
            try:
                parsed = schema.model_validate_json(_clean_model_text(response.content))
            except Exception as exc:
                if include_raw:
                    return {"raw": response, "parsed": None, "parsing_error": str(exc)}
                raise
            if include_raw:
                return {"raw": response, "parsed": parsed, "parsing_error": None}
            return parsed

        return RunnableLambda(parse_output)


class LLMRouter:
    """Manages open-source models from Google AI Studio (Gemma) and Meta (Llama via Ollama) with failover."""

    def __init__(self) -> None:
        self.settings = get_settings()

    def get_chat_model(self, provider: Optional[str] = None) -> tuple[BaseChatModel, str]:
        selected = (provider or self.settings.DEFAULT_PROVIDER).strip().lower()

        if selected == "google_gemma":
            if not self.settings.GOOGLE_API_KEY:
                logger.warning("GOOGLE_API_KEY is empty; failing over to meta_llama/mock")
                if self.settings.ENABLE_AUTO_FAILOVER:
                    return self.get_chat_model("meta_llama")
            from langchain_google_genai import ChatGoogleGenerativeAI

            model = ChatGoogleGenerativeAI(
                model=self.settings.GEMMA_MODEL,
                google_api_key=self.settings.GOOGLE_API_KEY,
                #temperature=0.2,
                request_timeout=MODEL_TIMEOUT_SECONDS,
                retries=1
            )
            return model, f"google_gemma:{self.settings.GEMMA_MODEL}"

        if selected == "meta_llama":
            try:
                from langchain_ollama import ChatOllama

                model = ChatOllama(
                    model=self.settings.LLAMA_MODEL,
                    base_url=self.settings.OLLAMA_BASE_URL,
                    temperature=0.2,
                    client_kwargs={"timeout": MODEL_TIMEOUT_SECONDS},
                )
                return model, f"meta_llama:{self.settings.LLAMA_MODEL}"
            except Exception as exc:
                logger.warning(f"Ollama initialization failed ({exc}); falling back to mock")
                return MockOrientationChatModel(), "mock:fallback"

        return MockOrientationChatModel(), "mock:orientation-senior-v2"

    def get_router_model(self) -> tuple[BaseChatModel, str]:
        if (
            self.settings.ROUTER_PROVIDER.strip().lower() == "groq"
            and self.settings.GROQ_API_KEY
        ):
            model = GroqRouterChatModel(
                model_name=self.settings.ROUTER_MODEL,
                api_key=self.settings.GROQ_API_KEY,
                timeout=15.0,
            )
            return model, f"groq:{self.settings.ROUTER_MODEL}"
        return self.get_chat_model()

    def invoke_with_failover(
        self, messages: list[BaseMessage], provider: Optional[str] = None
    ) -> tuple[AIMessage, str]:
        selected = (provider or self.settings.DEFAULT_PROVIDER).strip().lower()

        #grok as primary
        if self.settings.GROQ_API_KEY:
            try:
                groq_model = GroqRouterChatModel(
                    model_name=self.settings.ROUTER_MODEL,
                    api_key=self.settings.GROQ_API_KEY,
                    timeout=30.0,
                    json_mode=False,
                )
                response = groq_model.invoke(messages)
                return (
                    AIMessage(content=_clean_model_text(response.content)),
                    f"groq:{self.settings.ROUTER_MODEL}",
                )
            except Exception as groq_exc:
                logger.error(f"Primary Groq provider failed: {groq_exc}")

        # 2. Fallback google
        model, used_label = self.get_chat_model(selected)
        try:
            response = model.invoke(messages)
            return AIMessage(content=_clean_model_text(response.content)), f"{used_label}(failover)"
        except Exception as exc:
            logger.error(f"Fallback LLM provider '{used_label}' failed: {exc}")
            if self.settings.ENABLE_AUTO_FAILOVER and selected != "mock":
                fallback_target = "meta_llama" if selected == "google_gemma" else "mock"
                fb_model, fb_label = self.get_chat_model(fallback_target)
                try:
                    response = fb_model.invoke(messages)
                    return AIMessage(content=_clean_model_text(response.content)), f"{fb_label}(failover)"
                except Exception as fb_exc:
                    logger.error(f"Secondary failover '{fb_label}' failed: {fb_exc}")
                    mock_model = MockOrientationChatModel()
                    response = mock_model.invoke(messages)
                    return AIMessage(content=_clean_model_text(response.content)), "mock:emergency-failover"
            raise
    def get_embeddings(self, provider: Optional[str] = None) -> Any:
        selected = (provider or self.settings.DEFAULT_PROVIDER).strip().lower()
        if selected == "google_gemma" and self.settings.GOOGLE_API_KEY:
            try:
                from langchain_google_genai import GoogleGenerativeAIEmbeddings

                return GoogleGenerativeAIEmbeddings(
                    model=self.settings.EMBEDDING_MODEL,
                    google_api_key=self.settings.GOOGLE_API_KEY,
                    request_options={"timeout": MODEL_TIMEOUT_SECONDS},
                )
            except Exception as exc:
                logger.warning(f"Google embeddings unavailable ({exc}), using deterministic embeddings")
        return DeterministicMockEmbeddings()
