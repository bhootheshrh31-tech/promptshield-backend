"""PromptShield Egress PII & Credential Sanitizer.

Scans outgoing LLM responses (and stored prompt audit snippets) using compiled
regular expressions—and optional Microsoft Presidio NER when explicitly enabled
and installed—to mask sensitive data with `[REDACTED]` before delivery.

Categories detected:
    - EMAIL   : email addresses (e.g., rahul.sharma@example.com)
    - PHONE   : Indian and international phone numbers (e.g., +91-9876543210)
    - API_KEY : provider keys, tokens, JWTs, Bearer headers, and secret assignments
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

REDACTED_TAG = "[REDACTED]"

# Pre-compiled API key / credential patterns (evaluated BEFORE phone/email
# patterns so tokens containing digits are categorized accurately as API_KEY).
_API_KEY_PATTERNS: List[re.Pattern[str]] = [
    # OpenAI / Anthropic / generic sk-* keys
    re.compile(r"\bsk-(?:proj-|ant-|live-|test-)?[A-Za-z0-9_-]{12,}\b"),
    # Groq API keys
    re.compile(r"\bgsk_[A-Za-z0-9_-]{12,}\b"),
    # Hugging Face access tokens
    re.compile(r"\bhf_[A-Za-z0-9]{12,}\b"),
    # Google Cloud / Gemini API keys
    re.compile(r"\bAIza[0-9A-Za-z\-_]{20,}\b"),
    # AWS Access Key IDs
    re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    # GitHub personal/OAuth/fine-grained tokens
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}\b|\bgithub_pat_[A-Za-z0-9_]{22,}\b"),
    # Slack tokens
    re.compile(r"\bxox[baprs]-[0-9A-Za-z-]{16,}\b"),
    # JWT tokens
    re.compile(r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\b"),
]

# Bearer authorization headers (preserves "Bearer " label, redacts token value).
_BEARER_PATTERN = re.compile(
    r"(?i)(\bBearer\s+)(?!\[REDACTED\])([A-Za-z0-9._~+/=-]{16,})"
)

# Generic key-value secret assignments (preserves field name, redacts value).
_CREDENTIAL_KV_PATTERN = re.compile(
    r"(?i)\b((?:api[\s_-]*key|secret[\s_-]*key|access[\s_-]*token|auth[\s_-]*token|"
    r"private[\s_-]*key|client[\s_-]*secret|groq_api_key|openai_api_key|hf_api_key|"
    r"password|passwd|pwd)\s*[:=]\s*[\"']?)(?!\[REDACTED\])([^\s\"',;)\]]{6,})([\"']?)"
)

# Standard RFC-5322-inspired email regex.
_EMAIL_PATTERN = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)

# Non-backtracking Indian and international phone number patterns.
_PHONE_PATTERNS: List[re.Pattern[str]] = [
    # International prefix + 10-digit compact number: +91-9876543210, +919876543210
    re.compile(r"(?<!\w)\+\d{1,3}[\s.-]?\d{10}(?!\w)"),
    # International prefix + area code in parens: +1 (555) 123-4567
    re.compile(r"(?<!\w)\+\d{1,3}[\s.-]?\(\d{1,4}\)[\s.-]?\d{3,4}[\s.-]?\d{3,4}(?!\w)"),
    # International grouped format: +91 98765 43210, +1-800-555-0199, +44 20 7946 0958
    re.compile(r"(?<!\w)\+\d{1,3}[\s.-]?\d{2,5}[\s.-]\d{3,5}(?:[\s.-]\d{3,5})?(?!\w)"),
    # North American / parenthesized local format: (555) 123-4567
    re.compile(r"(?<!\w)\(\d{3}\)[\s.-]?\d{3}[\s.-]?\d{4}(?!\w)"),
    # Hyphen/space/dot separated 10-digit format: 555-123-4567
    re.compile(r"(?<!\w)\d{3}[\s.-]\d{3}[\s.-]\d{4}(?!\w)"),
    # Indian 10-digit mobile (optional leading 0): 9876543210, 09876543210, 98765-43210
    re.compile(r"(?<!\w)(?:0)?[6-9]\d{4}[\s-]?\d{5}(?!\w)"),
]


def _has_valid_phone_digits(candidate: str) -> bool:
    """Confirm candidate contains a plausible phone number digit count (10-15 digits)."""
    digit_count = sum(1 for ch in candidate if ch.isdigit())
    return 10 <= digit_count <= 15


@dataclass
class SanitizationResult:
    """Structured result emitted by the egress PII & credential sanitizer.

    Raw detected values are intentionally omitted from metadata to avoid
    re-introducing leaked secrets into audit logs or UI telemetry.
    """

    sanitized_text: str
    redactions_count: int
    redactions_by_type: Dict[str, int] = field(default_factory=dict)
    redaction_types: List[str] = field(default_factory=list)
    latency_ms: float = 0.0
    presidio_used: bool = False
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        """Serialize redaction summary without raw sensitive values."""
        return {
            "redactions_count": self.redactions_count,
            "redactions_by_type": dict(self.redactions_by_type),
            "redaction_types": list(self.redaction_types),
            "latency_ms": round(self.latency_ms, 2),
            "presidio_used": self.presidio_used,
            "error": self.error,
        }


class PIISanitizer:
    """Compiled regex + optional Microsoft Presidio egress redaction engine."""

    def __init__(self, enable_presidio: Optional[bool] = None) -> None:
        if enable_presidio is None:
            env_flag = os.getenv("PROMPTSHIELD_ENABLE_PRESIDIO", "false").strip().lower()
            enable_presidio = env_flag in {"1", "true", "yes", "on"}
        self.enable_presidio = bool(enable_presidio)
        self._presidio_analyzer = None
        if self.enable_presidio:
            self._init_presidio()

    def _init_presidio(self) -> None:
        """Lazily initialize Microsoft Presidio if installed and configured."""
        try:
            from presidio_analyzer import AnalyzerEngine  # type: ignore[import-not-found]

            self._presidio_analyzer = AnalyzerEngine()
        except Exception:
            self._presidio_analyzer = None

    def _record_redaction(self, counts: Dict[str, int], category: str, num: int = 1) -> None:
        if num > 0:
            counts[category] = counts.get(category, 0) + num

    def _apply_presidio(self, text: str, counts: Dict[str, int]) -> Tuple[str, bool]:
        """Optional secondary NER pass using Microsoft Presidio."""
        if self._presidio_analyzer is None:
            return text, False

        entity_map = {
            "EMAIL_ADDRESS": "EMAIL",
            "PHONE_NUMBER": "PHONE",
            "CREDIT_CARD": "CREDIT_CARD",
            "US_SSN": "SSN",
        }
        try:
            results = self._presidio_analyzer.analyze(
                text=text,
                entities=list(entity_map.keys()),
                language="en",
            )
        except Exception:
            return text, False

        # Filter out spans that overlap an existing [REDACTED] marker.
        filtered = []
        for item in results:
            snippet = text[item.start : item.end]
            if REDACTED_TAG in snippet:
                continue
            filtered.append(item)

        # Merge/sort right-to-left to preserve character offsets.
        filtered.sort(key=lambda r: (r.start, r.end), reverse=True)
        out = text
        last_start = len(out) + 1
        for item in filtered:
            if item.end > last_start:
                continue
            out = out[: item.start] + REDACTED_TAG + out[item.end :]
            last_start = item.start
            self._record_redaction(counts, entity_map.get(item.entity_type, "PII"))

        return out, True

    def sanitize(self, text: str) -> SanitizationResult:
        """Replace emails, phone numbers, and API keys/secrets with `[REDACTED]`."""
        start = time.perf_counter()
        if not isinstance(text, str):
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return SanitizationResult(
                sanitized_text="[Blocked: invalid non-text response under fail-closed policy.]",
                redactions_count=0,
                latency_ms=elapsed_ms,
                error=f"Expected string input, got {type(text).__name__}.",
            )

        sanitized = text
        counts: Dict[str, int] = {}

        # 1. API keys & secret credentials (known token formats)
        for pattern in _API_KEY_PATTERNS:
            sanitized, num = pattern.subn(REDACTED_TAG, sanitized)
            self._record_redaction(counts, "API_KEY", num)

        # 2. Bearer authorization headers
        def _replace_bearer(match: re.Match[str]) -> str:
            self._record_redaction(counts, "API_KEY", 1)
            return f"{match.group(1)}{REDACTED_TAG}"

        sanitized = _BEARER_PATTERN.sub(_replace_bearer, sanitized)

        # 3. Key-value credential assignments (api_key=..., password=..., etc.)
        def _replace_kv(match: re.Match[str]) -> str:
            self._record_redaction(counts, "API_KEY", 1)
            return f"{match.group(1)}{REDACTED_TAG}{match.group(3)}"

        sanitized = _CREDENTIAL_KV_PATTERN.sub(_replace_kv, sanitized)

        # 4. Email addresses
        sanitized, email_hits = _EMAIL_PATTERN.subn(REDACTED_TAG, sanitized)
        self._record_redaction(counts, "EMAIL", email_hits)

        # 5. Indian and international phone numbers
        for pattern in _PHONE_PATTERNS:

            def _replace_phone(match: re.Match[str]) -> str:
                token = match.group(0)
                if not _has_valid_phone_digits(token):
                    return token
                self._record_redaction(counts, "PHONE", 1)
                return REDACTED_TAG

            sanitized = pattern.sub(_replace_phone, sanitized)

        # 6. Optional Microsoft Presidio pass
        presidio_used = False
        if self.enable_presidio and self._presidio_analyzer is not None:
            sanitized, presidio_used = self._apply_presidio(sanitized, counts)

        total_redactions = sum(counts.values())
        redaction_types = sorted(counts.keys())
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        return SanitizationResult(
            sanitized_text=sanitized,
            redactions_count=total_redactions,
            redactions_by_type=counts,
            redaction_types=redaction_types,
            latency_ms=elapsed_ms,
            presidio_used=presidio_used,
        )
