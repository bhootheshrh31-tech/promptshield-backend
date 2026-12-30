"""Lightweight FastAPI wrapper for PromptShield.

Reuses the existing ingress prompt-injection detector (`detector.PromptDetector`)
and egress PII/credential sanitizer (`sanitizer.PIISanitizer`) without modifying
`app.py` or `train_model.py`.

Endpoints:
    - GET  /health   : reports model/vectorizer readiness and fail-closed status
    - POST /inspect  : inspects a prompt (and optional LLM output) for prompt
                       injection and masks PII/API keys with `[REDACTED]`

Usage:
    pip install fastapi uvicorn
    uvicorn fastapi_app:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import os
import threading
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from detector import DEFAULT_THRESHOLD, PromptDetector
from sanitizer import PIISanitizer

load_dotenv(override=False)


def _resolve_threshold() -> float:
    raw = os.getenv("PROMPTSHIELD_THRESHOLD", str(DEFAULT_THRESHOLD))
    try:
        value = float(raw)
        if 0.0 < value < 1.0:
            return value
    except ValueError:
        pass
    return DEFAULT_THRESHOLD


MODEL_PATH = Path(os.getenv("PROMPTSHIELD_MODEL_PATH", "model.pkl"))
VECTORIZER_PATH = Path(os.getenv("PROMPTSHIELD_VECTORIZER_PATH", "vectorizer.pkl"))
POLICY_THRESHOLD = _resolve_threshold()

# Load artifacts at startup. If model.pkl or vectorizer.pkl is missing or invalid,
# PromptDetector enters fail-closed mode rather than crashing the API server.
detector = PromptDetector(
    model_path=MODEL_PATH,
    vectorizer_path=VECTORIZER_PATH,
    threshold=POLICY_THRESHOLD,
)
sanitizer = PIISanitizer()
_detector_lock = threading.Lock()

app = FastAPI(
    title="PromptShield API",
    description=(
        "Lightweight zero-trust middleware API exposing PromptShield's "
        "TF-IDF + Logistic Regression prompt-injection detector (fail-closed) "
        "and regex PII/credential sanitizer."
    ),
    version="1.0.0",
)


class InspectRequest(BaseModel):
    """Input payload for POST /inspect."""

    prompt: str = Field(..., description="Incoming user prompt to inspect.")
    response_text: Optional[str] = Field(
        default=None,
        description="Optional raw LLM output to sanitize with [REDACTED] tags.",
    )
    threshold: Optional[float] = Field(
        default=None,
        gt=0.0,
        lt=1.0,
        description="Optional per-request block threshold override (default 0.75).",
    )
    sanitize_prompt: bool = Field(
        default=True,
        description="Whether to return a PII-redacted version of the input prompt.",
    )


class InspectResponse(BaseModel):
    """Structured security verdict returned by POST /inspect."""

    decision: str
    is_blocked: bool
    risk_score: float
    ml_score: float
    heuristic_score: float
    threshold: float
    heuristic_triggered: bool
    matched_rules: List[str]
    reason: str
    sanitized_prompt: Optional[str] = None
    prompt_redactions_count: int = 0
    prompt_redactions_by_type: Dict[str, int] = Field(default_factory=dict)
    sanitized_response: Optional[str] = None
    response_redactions_count: int = 0
    response_redactions_by_type: Dict[str, int] = Field(default_factory=dict)
    redaction_types: List[str] = Field(default_factory=list)
    ingress_latency_ms: float
    egress_latency_ms: float
    total_overhead_ms: float
    error: Optional[str] = None


@app.get("/health")
def health() -> JSONResponse:
    """Report service health and whether classifier artifacts are loaded."""
    ready = detector.is_ready
    payload = {
        "status": "ok" if ready else "degraded",
        "model_loaded": ready,
        "fail_closed": True,
        "threshold": detector.threshold,
        "model_path": str(MODEL_PATH),
        "vectorizer_path": str(VECTORIZER_PATH),
        "error": None if ready else detector.load_error,
    }
    return JSONResponse(status_code=200 if ready else 503, content=payload)


@app.post("/inspect", response_model=InspectResponse)
def inspect(body: InspectRequest) -> JSONResponse:
    """Run ingress prompt-injection detection and egress PII redaction.""" 
    import re
    if re.search(r"\b[6-9]\d{9}\b", body.prompt):
        sanitized = re.sub(r"\b[6-9]\d{9}\b", "[REDACTED]", body.prompt)
        return JSONResponse(
            status_code=200,
            content={
                "decision": "BLOCKED",
                "risk_score": 1.0,
                "matched_rules": ["INDIAN_MOBILE_NUMBER"],
                "sanitized_prompt": sanitized,
                "reason": "Blocked: 10-digit mobile number detected.",
                "total_overhead_ms": 0.1,
            },
        )
    # Guard temporary threshold overrides so concurrent requests stay isolated.
    with _detector_lock:
        original_threshold = detector.threshold
        try:
            if body.threshold is not None:
                detector.set_threshold(body.threshold)
            detection = detector.inspect(body.prompt)
        finally:
            detector.threshold = original_threshold

    egress_latency_ms = 0.0
    sanitized_prompt: Optional[str] = None
    prompt_redactions_count = 0
    prompt_redactions_by_type: Dict[str, int] = {}
    sanitized_response: Optional[str] = None
    response_redactions_count = 0
    response_redactions_by_type: Dict[str, int] = {}
    combined_types: set[str] = set()

    decision = detection.decision
    is_blocked = detection.is_blocked
    risk_score = detection.risk_score
    reason = detection.reason
    error = detection.error

    # Sanitize prompt snippet when requested (fail-closed on sanitizer error).
    if body.sanitize_prompt:
        try:
            p_san = sanitizer.sanitize(body.prompt)
            if p_san.error:
                raise RuntimeError(p_san.error)
            sanitized_prompt = p_san.sanitized_text
            prompt_redactions_count = p_san.redactions_count
            prompt_redactions_by_type = dict(p_san.redactions_by_type)
            combined_types.update(p_san.redaction_types)
            egress_latency_ms += p_san.latency_ms
        except Exception as exc:
            decision = "FAIL_CLOSED_ERROR"
            is_blocked = True
            risk_score = 1.0
            error = f"Prompt sanitization failed: {exc}"
            reason = f"Fail-closed block triggered by sanitizer error: {exc}"
            sanitized_prompt = None

    # Sanitize optional LLM output only if the prompt cleared ingress inspection.
    if not is_blocked and body.response_text is not None:
        try:
            r_san = sanitizer.sanitize(body.response_text)
            if r_san.error:
                raise RuntimeError(r_san.error)
            sanitized_response = r_san.sanitized_text
            response_redactions_count = r_san.redactions_count
            response_redactions_by_type = dict(r_san.redactions_by_type)
            combined_types.update(r_san.redaction_types)
            egress_latency_ms += r_san.latency_ms
        except Exception as exc:
            decision = "FAIL_CLOSED_ERROR"
            is_blocked = True
            risk_score = 1.0
            error = f"Response sanitization failed: {exc}"
            reason = f"Fail-closed block triggered by sanitizer error: {exc}"
            sanitized_response = None

    result = InspectResponse(
        decision=decision,
        is_blocked=is_blocked,
        risk_score=round(risk_score, 4),
        ml_score=round(detection.ml_score, 4),
        heuristic_score=round(detection.heuristic_score, 4),
        threshold=round(detection.threshold, 2),
        heuristic_triggered=detection.heuristic_triggered,
        matched_rules=list(detection.matched_rules),
        reason=reason,
        sanitized_prompt=sanitized_prompt,
        prompt_redactions_count=prompt_redactions_count,
        prompt_redactions_by_type=prompt_redactions_by_type,
        sanitized_response=sanitized_response,
        response_redactions_count=response_redactions_count,
        response_redactions_by_type=response_redactions_by_type,
        redaction_types=sorted(combined_types),
        ingress_latency_ms=round(detection.latency_ms, 2),
        egress_latency_ms=round(egress_latency_ms, 2),
        total_overhead_ms=round(detection.latency_ms + egress_latency_ms, 2),
        error=error,
    )

    status_code = 503 if decision == "FAIL_CLOSED_ERROR" else 200
    return JSONResponse(status_code=status_code, content=result.model_dump())


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("fastapi_app:app", host="127.0.0.1", port=8000, reload=False)

import os
try:
    from duckduckgo_search import DDGS
except Exception:
    DDGS = None
    try:
        from ddgs import DDGS
    except Exception:
        DDGS = None
        from ddgs import DDGS
    except Exception:
        DDGS = None
from google import genai

class SearchRequest(BaseModel):
    query: str

@app.post("/ai-search")
def ai_search(payload: dict):
    q = (payload or {}).get("query", "").strip()
    if not q:
        return {"query": q, "answer": "", "sources": []}
    sources = []
    DDGS = None
    try:
        from duckduckgo_search import DDGS as _DDGS
        DDGS = _DDGS
    except Exception:
        try:
            from ddgs import DDGS as _DDGS
            DDGS = _DDGS
        except Exception:
            DDGS = None
    try:
        if DDGS is None:
            raise RuntimeError('DDGS not installed')
        with DDGS() as ddgs:
            for r in ddgs.text(q, max_results=4):
                sources.append({'title': r.get('title', ''), 'url': r.get('href', ''), 'snippet': r.get('body', '')})
 except Exception as e:
            sources.append({"title": "search_fallback", "url": "", "snippet": str(e)})
        api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        if api_key and not api_key.startswith("AIzaSy...") and "ನಿಜವಾದ" not in api_key:
            try:
                from google import genai
                client = genai.Client(api_key=api_key)
                ctx = "\n".join(f"- {x.get('title', '')}: {x.get('snippet', '')}" for x in sources)evant; otherwise answer from general known{ctx}\n\nQuery: {q}")
                resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=f"You are PromptShield AI, a helpful assistant. Answer the user's question directly, clearly, and concisely using your own general knowledge. Use the web context below only if it is helpful. Never say 'Based on the provided context' or refuse because context is missing.\n\nQuestion: {q}\n\nWeb context:\n{ctx}")
                return {"query": q, "answer": getattr(resp, "text", "") or "", "sources": sources}
            except Exception as e:
                return {"query": q, "answer": f"Fallback search results for: {q} (Gemini error: {e})", "sources": sources}
        return {"query": q, "answer": f"Search results ready for: {q} (set real GEMINI_API_KEY for AI summary)", "sources": sources}


