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

class InputGuard:
    """Validates input size and masks PII before intent classification."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self._pii_regexes = [(name, re.compile(pat), repl) for name, pat, repl in PII_PATTERNS]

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
