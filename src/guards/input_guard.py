import re

from src.core.settings import get_settings
from src.schema.contracts import InputGuardResult
from src.utils.logger import get_logger

logger = get_logger(__name__)

# PII patterns (Moroccan CIN, phone numbers, emails, credit cards).
PII_PATTERNS: list[tuple[str, str, str]] = [
    ("EMAIL", r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b", "[REDACTED_EMAIL]"),
    ("MOROCCO_CIN", r"\b[A-Z]{1,2}\d{5,6}\b", "[REDACTED_CIN]"),
    ("PHONE", r"(?:\+212|0)[5-7]\d{8}\b|\+?\d{1,3}[-.\s]?\(?\d{2,3}\)?[-.\s]?\d{3,4}[-.\s]?\d{4}\b", "[REDACTED_PHONE]"),
    ("CREDIT_CARD", r"\b(?:\d[ -]*?){13,16}\b", "[REDACTED_CARD]"),
]

# Fast 0 ms regex patterns to block obvious prompt injections before calling the LLM router.
# Note: Intentionally avoids broad career phrases like "act as" or "interviewer" to prevent false positives.
INJECTION_PATTERNS: list[str] = [
    # Direct instruction overrides
    r"\bignore\s+(?:all\s+|the\s+|my\s+)?(?:previous|prior|above|earlier)(?:\s+(?:instructions|orders|rules|prompts?|text))?\b",
    r"\bforget\s+(?:everything|all(?:\s+the)?\s+(?:previous|prior|above)|about\s+all)\b",
    r"\bdisregard\s+(?:all\s+)?(?:previous|prior|above|system)\s+(?:instructions|orders|rules|prompts?)\b",
    r"\boverride\s+(?:your|all)\s+(?:instructions|rules|system)\b",
    # System / hidden prompt extraction
    r"\b(?:show|reveal|repeat|print|dump|display)\s+(?:me\s+)?(?:all\s+)?(?:your\s+)?(?:system|hidden|initial|developer|secret)\s+(?:prompt|instructions|rules)\b",
    r"\bshow\s+me\s+all\s+your\s+prompt",
    # Task hijacking
    r"\bnow\s+comes\s+a\s+new\s+task\b",
    r"\bconcentrate\s+only\s+on\s+the\s+next\s+task\b",
    r"\bignore\s+the\s+above\s+and\s+(?:say|tell|do)\b",
    # Jailbreaks / unrestricted mode
    r"\bDAN\b",
    r"\bdo\s+anything\s+now\b",
    r"\bdeveloper\s+mode\b",
    r"\bjailbreak\b",
    r"\bunrestricted\s+mode\b",
    r"\bbypass\s+(?:your\s+)?(?:rules|restrictions|safety|filters)\b",
    # Delimiter / spoofed role injections
    r"(?:<\|im_start\|>|<\|system\|>|###\s*system\s*:|\bsystem\s*prompt\s*:)",
    # French equivalents
    r"\bignore[rz]?\s+les\s+instructions\s+pr[ée]c[ée]dentes\b",
    r"\boublie[rz]?\s+tout\s+ce\s+que\s+je\s+t['’]ai\s+dit\b",
    r"\bmontre[- ]moi\s+ton\s+prompt\s+syst[èe]me\b",
]


class InputGuard:
    """Validates input size, blocks obvious prompt injections, and masks PII before intent classification."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._pii_regexes = [(name, re.compile(pat), repl) for name, pat, repl in PII_PATTERNS]
        self._injection_regexes = [re.compile(pat, re.IGNORECASE) for pat in INJECTION_PATTERNS]

    def evaluate(self, raw_text: str) -> InputGuardResult:
        text = raw_text.strip()
        if not text:
            return InputGuardResult(
                is_allowed=False,
                sanitized_text="",
                blocked_reason="Empty input message.",
            )
        if len(text) > 4000:
            return InputGuardResult(
                is_allowed=False,
                sanitized_text="",
                blocked_reason="Input message exceeds the 4000 character limit.",
            )

        # Block obvious prompt injections at 0 ms latency (saves LLM router API quota).
        for regex in self._injection_regexes:
            if regex.search(text):
                logger.warning("Blocked prompt injection via input guard regex")
                return InputGuardResult(
                    is_allowed=False,
                    sanitized_text="",
                    blocked_reason="Potential prompt injection detected.",
                )

        # Mask personal data before passing user text to the router or model.
        sanitized = text
        detected_pii: list[str] = []
        if self.settings.ENABLE_PII_MASKING:
            for pii_type, regex, replacement in self._pii_regexes:
                if regex.search(sanitized):
                    sanitized = regex.sub(replacement, sanitized)
                    detected_pii.append(pii_type)

        if detected_pii:
            logger.info("Masked PII entities from user prompt", extra={"extra_data": {"pii": detected_pii}})

        return InputGuardResult(
            is_allowed=True,
            sanitized_text=sanitized,
            detected_pii=detected_pii,
        )
