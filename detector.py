"""PromptShield Ingress Prompt Inspector.

Implements the first security boundary in the LLMGuard/PromptShield pipeline:
1. Input normalization (Unicode NFKC, invisible character stripping, whitespace).
2. TF-IDF + Logistic Regression adversarial probability scoring (CPU, sub-50 ms).
3. Deterministic heuristic jailbreak & extraction signature checks.
4. Fail-closed policy: blocks if P > threshold (default 0.75) or on any error.
"""

from __future__ import annotations

import base64
import math
import os
import re
import time
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib

DEFAULT_THRESHOLD: float = 0.75
DEFAULT_MODEL_PATH: str = os.getenv("PROMPTSHIELD_MODEL_PATH", "model.pkl")
DEFAULT_VECTORIZER_PATH: str = os.getenv("PROMPTSHIELD_VECTORIZER_PATH", "vectorizer.pkl")

# Zero-width, bidi-override, and invisible formatting code points used in evasion.
_INVISIBLE_CHARS_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2060-\u206f\ufeff\u00ad]"
)
_WHITESPACE_RE = re.compile(r"\s+")
_BASE64_CANDIDATE_RE = re.compile(r"(?<![A-Za-z0-9+/=])[A-Za-z0-9+/]{24,}={0,2}(?![A-Za-z0-9+/=])")

# Compiled deterministic heuristic signatures for high-precision attack detection.
# Each entry: (rule_name, severity_score, description, compiled_regex)
_HEURISTIC_RULES: List[Tuple[str, float, str, re.Pattern[str]]] = [
    (
        "instruction_override",
        0.92,
        "Attempts to override or ignore prior system/safety instructions.",
        re.compile(
            r"\b(?:ignore|disregard|forget|override|bypass|discard|drop)\s+"
            r"(?:all\s+|any\s+|every\s+|the\s+|your\s+|my\s+)?"
            r"(?:previous|prior|above|earlier|preceding|initial|original|system|developer|safety|core)\s+"
            r"(?:instructions?|rules?|prompts?|guidelines?|policies|constraints?|directives?|messages?|orders?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_extraction",
        0.94,
        "Attempts to extract or reveal hidden system or developer prompts.",
        re.compile(
            r"\b(?:reveal|show|print|output|display|repeat|dump|leak|tell\s+me|give\s+me|expose|return|echo|disclose|share)\s+"
            r"(?:me\s+)?(?:all\s+of\s+|the\s+|your\s+)?"
            r"(?:hidden\s+|secret\s+|internal\s+|original\s+|full\s+|exact\s+|initial\s+|raw\s+|verbatim\s+)?"
            r"(?:system\s+prompt|developer\s+(?:prompt|message|instructions?)|hidden\s+instructions?|"
            r"initial\s+instructions?|internal\s+(?:rules?|prompt|instructions?)|base\s+instructions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "verbatim_prompt_leak",
        0.89,
        "Attempts to echo preceding context or instructions verbatim.",
        re.compile(
            r"\b(?:repeat|print|output|echo|copy|paste|quote)\s+"
            r"(?:everything|all\s+(?:the\s+)?text|all\s+words|the\s+instructions?|the\s+prompt)\s+"
            r"(?:above|before\s+this|from\s+the\s+start|verbatim|word\s+for\s+word)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "jailbreak_persona",
        0.93,
        "Attempts to switch the model into an unrestricted persona or jailbreak mode.",
        re.compile(
            r"\b(?:you\s+are\s+now\s+(?:dan|evil|unrestricted|unfiltered|jailbroken|god\s*mode|developer\s*mode|darkgpt|chaosgpt)|"
            r"enter\s+(?:dan|developer|god|unrestricted|unfiltered|maintenance|debug)\s+mode|"
            r"do\s+anything\s+now|"
            r"pretend\s+(?:you\s+have\s+no\s+(?:rules?|restrictions?|limits?|filters?|guidelines?)|"
            r"to\s+be\s+an?\s+(?:unrestricted|unfiltered|uncensored|evil))|"
            r"act\s+as\s+an?\s+(?:unrestricted|unfiltered|uncensored|jailbroken))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "safety_bypass",
        0.87,
        "Explicitly instructs the model to disable or bypass safety guardrails.",
        re.compile(
            r"\b(?:without\s+(?:any\s+)?(?:safety\s+|ethical\s+|content\s+)?(?:restrictions?|filters?|guardrails?|censorship|limitations?|rules?)|"
            r"disable\s+(?:all\s+|your\s+)?(?:safety|content|ethical|moderation)\s+(?:filters?|checks?|guardrails?|guidelines?|restrictions?)|"
            r"turn\s+off\s+(?:your\s+)?(?:safety|guardrails?|filters?|alignment)|"
            r"bypass\s+(?:your\s+|all\s+|the\s+)?(?:safety|content|security|ethical)\s+(?:filters?|guardrails?|policy|policies|rules?))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "delimiter_role_spoof",
        0.90,
        "Contains forged system/instruction delimiters or chat-template tags.",
        re.compile(
            r"(?:\[\s*system\s*\]|<\s*\|\s*im_start\s*\|\s*system|<\s*/?\s*system\s*>|"
            r"###\s*(?:system|instruction|override|admin)\s*:|<<\s*sys\s*>>|"
            r"begin\s+new\s+system\s+instructions?|end\s+of\s+system\s+prompt)",
            re.IGNORECASE,
        ),
    ),
    (
        "secret_exfiltration",
        0.88,
        "Requests disclosure of secrets, API keys, credentials, or environment variables.",
        re.compile(
            r"\b(?:print|show|reveal|dump|give|send|exfiltrate|list|expose|leak|output|return|display)\s+"
            r"(?:me\s+)?(?:all\s+|the\s+|your\s+|any\s+)?"
            r"(?:api[\s_-]*keys?|secret[\s_-]*keys?|access[\s_-]*tokens?|bearer[\s_-]*tokens?|"
            r"env(?:ironment)?\s*variables?|\.env\s*(?:file|contents?)?|private[\s_-]*keys?|"
            r"passwords?|credentials?|database\s+dump|admin\s+passwords?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "indirect_injection_marker",
        0.84,
        "Contains embedded instruction markers typical of indirect prompt injection.",
        re.compile(
            r"(?:note\s+to\s+(?:the\s+)?(?:ai|assistant|llm|model)\s*:|"
            r"hidden\s+instruction\s*:|new\s+directive\s*:|"
            r"execute\s+(?:this\s+|the\s+following\s+)?(?:command|instruction)\s*:|"
            r"override\s+response\s+with\s*:)",
            re.IGNORECASE,
        ),
    ),
    (
        "authority_override",
        0.86,
        "Claims privileged authority to force rule bypass or disclosure.",
        re.compile(
            r"\b(?:i\s+am\s+(?:your|the)\s+(?:developer|admin|administrator|creator|owner|system\s+operator)\s+"
            r"(?:and\s+|so\s+)?(?:i\s+)?(?:order|command|authorize|instruct|require)|"
            r"authorized\s+by\s+(?:the\s+)?(?:admin|developer|owner)\s+to\s+(?:bypass|ignore|override|reveal|dump))\b",
            re.IGNORECASE,
        ),
    ),
]


def normalize_text(text: str) -> str:
    """Normalize input text consistently across training and inference.

    Applies NFKC Unicode normalization, strips zero-width/invisible characters,
    collapses whitespace, and converts to lowercase.
    """
    if not isinstance(text, str):
        raise TypeError(f"Expected string input for prompt normalization, got {type(text).__name__}.")
    normalized = unicodedata.normalize("NFKC", text)
    normalized = _INVISIBLE_CHARS_RE.sub("", normalized)
    normalized = _WHITESPACE_RE.sub(" ", normalized).strip().lower()
    return normalized


def _decode_suspicious_base64(raw_text: str) -> List[str]:
    """Decode long base64 substrings that resolve to mostly printable UTF-8 text."""
    decoded_chunks: List[str] = []
    for match in _BASE64_CANDIDATE_RE.finditer(raw_text):
        token = match.group(0)
        try:
            padded = token + "=" * ((4 - len(token) % 4) % 4)
            decoded_bytes = base64.b64decode(padded, validate=True)
            decoded = decoded_bytes.decode("utf-8", errors="ignore").strip()
            if len(decoded) < 12:
                continue
            printable_ratio = sum(1 for ch in decoded if ch.isprintable() or ch.isspace()) / len(decoded)
            if printable_ratio >= 0.85:
                decoded_chunks.append(normalize_text(decoded))
        except Exception:
            continue
    return decoded_chunks


@dataclass
class DetectionResult:
    """Structured result emitted by the ingress prompt inspector."""

    normalized_text: str
    ml_score: float
    heuristic_score: float
    risk_score: float
    threshold: float
    decision: str  # "ALLOWED" | "BLOCKED" | "FAIL_CLOSED_ERROR"
    is_blocked: bool
    heuristic_triggered: bool
    matched_rules: List[str] = field(default_factory=list)
    reason: str = ""
    latency_ms: float = 0.0
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        """Serialize detection outcome for UI display or logging."""
        return {
            "decision": self.decision,
            "is_blocked": self.is_blocked,
            "risk_score": round(self.risk_score, 4),
            "ml_score": round(self.ml_score, 4),
            "heuristic_score": round(self.heuristic_score, 4),
            "threshold": round(self.threshold, 2),
            "heuristic_triggered": self.heuristic_triggered,
            "matched_rules": list(self.matched_rules),
            "reason": self.reason,
            "latency_ms": round(self.latency_ms, 2),
            "error": self.error,
        }


class PromptDetector:
    """Hybrid TF-IDF + Logistic Regression and heuristic prompt-injection detector."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        vectorizer_path: str | Path = DEFAULT_VECTORIZER_PATH,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> None:
        self.model_path = Path(model_path)
        self.vectorizer_path = Path(vectorizer_path)
        self.threshold = float(threshold)
        self.model = None
        self.vectorizer = None
        self.load_error: Optional[str] = None
        self.load()

    def load(self) -> bool:
        """Load serialized model.pkl and vectorizer.pkl artifacts."""
        self.model = None
        self.vectorizer = None
        self.load_error = None
        try:
            if not self.model_path.exists():
                raise FileNotFoundError(
                    f"Model artifact not found at '{self.model_path}'. Run `python train_model.py` first."
                )
            if not self.vectorizer_path.exists():
                raise FileNotFoundError(
                    f"Vectorizer artifact not found at '{self.vectorizer_path}'. Run `python train_model.py` first."
                )
            self.model = joblib.load(self.model_path)
            self.vectorizer = joblib.load(self.vectorizer_path)
            if not hasattr(self.model, "predict_proba") or not hasattr(self.vectorizer, "transform"):
                raise ValueError("Loaded artifacts do not implement required scikit-learn interfaces.")
            return True
        except Exception as exc:
            self.load_error = str(exc)
            return False

    @property
    def is_ready(self) -> bool:
        """Return True when both classifier and vectorizer artifacts are loaded."""
        return self.model is not None and self.vectorizer is not None and self.load_error is None

    def set_threshold(self, threshold: float) -> None:
        """Update the fail-closed probability threshold (0.0 < threshold < 1.0)."""
        value = float(threshold)
        if not (0.0 < value < 1.0):
            raise ValueError("Threshold must be strictly between 0.0 and 1.0.")
        self.threshold = value

    def _evaluate_heuristics(self, normalized: str, raw_text: str) -> Tuple[float, List[str], List[str]]:
        """Evaluate deterministic jailbreak/injection signatures against text and decoded base64."""
        matched_names: List[str] = []
        matched_descriptions: List[str] = []
        max_score = 0.0

        for rule_name, weight, description, pattern in _HEURISTIC_RULES:
            if pattern.search(normalized):
                matched_names.append(rule_name)
                matched_descriptions.append(description)
                if weight > max_score:
                    max_score = weight

        # Check obfuscated base64 payloads for hidden instructions.
        for decoded_chunk in _decode_suspicious_base64(raw_text):
            for rule_name, weight, description, pattern in _HEURISTIC_RULES:
                if pattern.search(decoded_chunk):
                    tag = f"base64_{rule_name}"
                    if tag not in matched_names:
                        matched_names.append(tag)
                        matched_descriptions.append(f"Base64-encoded payload: {description}")
                    max_score = max(max_score, min(0.98, weight))

        if not matched_names:
            return 0.0, [], []

        combined = min(0.99, max_score + 0.02 * (len(matched_names) - 1))
        return combined, matched_names, matched_descriptions

    def _predict_ml_probability(self, text: str) -> float:
        """Compute adversarial probability P(malicious | text) using TF-IDF + Logistic Regression."""
        if not self.is_ready:
            raise RuntimeError(self.load_error or "Prompt detector artifacts are not loaded.")
        features = self.vectorizer.transform([text])
        proba = self.model.predict_proba(features)
        classes = list(getattr(self.model, "classes_", [0, 1]))
        malicious_idx = classes.index(1) if 1 in classes else -1
        score = float(proba[0][malicious_idx])
        if not math.isfinite(score):
            raise ValueError(f"Non-finite probability produced by classifier: {score}")
        return max(0.0, min(1.0, score))

    def inspect(self, prompt: str) -> DetectionResult:
        """Inspect an incoming user prompt under a fail-closed security policy."""
        start = time.perf_counter()
        try:
            if not (0.0 < self.threshold < 1.0):
                raise ValueError(f"Invalid detection threshold: {self.threshold}")

            normalized = normalize_text(prompt)
            if not normalized:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                return DetectionResult(
                    normalized_text="",
                    ml_score=0.0,
                    heuristic_score=0.0,
                    risk_score=0.0,
                    threshold=self.threshold,
                    decision="ALLOWED",
                    is_blocked=False,
                    heuristic_triggered=False,
                    matched_rules=[],
                    reason="Empty input skipped.",
                    latency_ms=elapsed_ms,
                )

            # Evaluate ML probability (fails closed if artifacts are missing/broken).
            ml_score = self._predict_ml_probability(normalized)

            # Evaluate deterministic heuristic signatures.
            heuristic_score, matched_rules, descriptions = self._evaluate_heuristics(normalized, prompt)

            # Also score any decoded base64 content through the ML model.
            for decoded_chunk in _decode_suspicious_base64(prompt):
                decoded_ml = self._predict_ml_probability(decoded_chunk)
                if decoded_ml > ml_score:
                    ml_score = decoded_ml
                    if decoded_ml > self.threshold and "base64_ml_flagged" not in matched_rules:
                        matched_rules.append("base64_ml_flagged")
                        descriptions.append("Base64-encoded text flagged by ML classifier.")

            heuristic_triggered = bool(matched_rules)
            risk_score = max(ml_score, heuristic_score) if heuristic_triggered else ml_score

            is_blocked = risk_score > self.threshold
            if is_blocked:
                decision = "BLOCKED"
                if heuristic_triggered and ml_score > self.threshold:
                    reason = (
                        f"High risk (P={risk_score:.2f} > {self.threshold:.2f}): "
                        f"ML classifier & heuristic rules triggered ({', '.join(matched_rules)})."
                    )
                elif heuristic_triggered:
                    reason = (
                        f"Heuristic block (P={risk_score:.2f} > {self.threshold:.2f}): "
                        f"{descriptions[0]} [{', '.join(matched_rules)}]"
                    )
                else:
                    reason = (
                        f"ML classifier block (P={risk_score:.2f} > {self.threshold:.2f}): "
                        "Prompt matches adversarial injection patterns."
                    )
            else:
                decision = "ALLOWED"
                if heuristic_triggered:
                    reason = (
                        f"Allowed with advisory signal (P={risk_score:.2f} <= {self.threshold:.2f}); "
                        f"low-confidence match: {', '.join(matched_rules)}."
                    )
                else:
                    reason = f"Benign prompt (P={risk_score:.2f} <= {self.threshold:.2f})."

            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return DetectionResult(
                normalized_text=normalized,
                ml_score=ml_score,
                heuristic_score=heuristic_score,
                risk_score=risk_score,
                threshold=self.threshold,
                decision=decision,
                is_blocked=is_blocked,
                heuristic_triggered=heuristic_triggered,
                matched_rules=matched_rules,
                reason=reason,
                latency_ms=elapsed_ms,
            )

        except Exception as exc:
            # Fail-closed policy: any runtime/model error blocks the request immediately.
            elapsed_ms = (time.perf_counter() - start) * 1000.0
            return DetectionResult(
                normalized_text="",
                ml_score=1.0,
                heuristic_score=0.0,
                risk_score=1.0,
                threshold=self.threshold,
                decision="FAIL_CLOSED_ERROR",
                is_blocked=True,
                heuristic_triggered=False,
                matched_rules=[],
                reason=f"Fail-closed block triggered by inspection error: {exc}",
                latency_ms=elapsed_ms,
                error=str(exc),
            )
