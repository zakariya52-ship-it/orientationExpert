import re

from src.core.settings import get_settings
from src.schema.contracts import DocumentChunk, OutputGuardResult
from src.utils.helpers import tokenize
from src.utils.logger import get_logger

logger = get_logger(__name__)

SECRET_PATTERNS = [
    r"AIza[0-9A-Za-z\-_]{20,}",
    r"sk-[0-9A-Za-z\-_]{20,}",
    r"tvly-[0-9A-Za-z\-_]{16,}",
]


class OutputGuard:
    """Production Output Guardrail verifying secret hygiene and source grounding."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._secret_regexes = [re.compile(p) for p in SECRET_PATTERNS]

    def evaluate(
        self,
        response_text: str,
        sources: list[DocumentChunk],
        is_chitchat: bool = False,
        used_web_fallback: bool = False,
    ) -> OutputGuardResult:
        cleaned = response_text.strip()
        issues: list[str] = []

        # 1. Scrub any accidental API key / secret leakage
        for regex in self._secret_regexes:
            if regex.search(cleaned):
                cleaned = regex.sub("[REDACTED_SECRET]", cleaned)
                issues.append("secret_redacted")
                logger.error("Secret pattern scrubbed from model output")

        if is_chitchat or not self.settings.ENABLE_HALLUCINATION_GUARD:
            return OutputGuardResult(
                is_grounded=True,
                confidence_score=1.0,
                final_response=cleaned,
                issues=issues,
                disclaimer_added=False,
            )

        # 2. Grounding / Hallucination Verification against retrieved documents
        if not sources:
            disclaimer = (
                "\n\n> *Note: No verified local or web records were retrieved for this specific query. "
                "Please confirm official admission or hiring details with the relevant institution.*"
            )
            return OutputGuardResult(
                is_grounded=False,
                confidence_score=0.25,
                final_response=cleaned + disclaimer,
                issues=issues + ["no_supporting_sources"],
                disclaimer_added=True,
            )

        source_corpus = " ".join(f"{doc.title} {doc.content}" for doc in sources)
        source_tokens = tokenize(source_corpus)
        response_tokens = tokenize(cleaned)

        if not response_tokens:
            return OutputGuardResult(
                is_grounded=False,
                confidence_score=0.0,
                final_response="I could not generate a valid grounded response. Please try again.",
                issues=issues + ["empty_response"],
                disclaimer_added=False,
            )

        overlap = len(response_tokens.intersection(source_tokens)) / max(1, len(response_tokens))
        # Blend token grounding with top source relevance score
        top_doc_score = max(doc.relevance_score for doc in sources)
        confidence = round(min(1.0, (overlap * 0.65) + (top_doc_score * 0.55)), 3)

        disclaimer_added = False
        is_grounded = overlap > 0 and confidence >= 0.22

        if used_web_fallback:
            cleaned += (
                "\n\n> *Source Note: This response includes live web search results because "
                "specific records were not present in the local Redis knowledge base.*"
            )
            disclaimer_added = True
        elif not is_grounded:
            issues.append("low_grounding_overlap")
            cleaned += (
                "\n\n> *Verification Note: Some details in this answer extend beyond the stored "
                "knowledge base. Please verify official requirements directly.*"
            )
            disclaimer_added = True

        return OutputGuardResult(
            is_grounded=is_grounded,
            confidence_score=confidence,
            final_response=cleaned,
            issues=issues,
            disclaimer_added=disclaimer_added,
        )
