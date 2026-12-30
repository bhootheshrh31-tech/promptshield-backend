"""Lightweight FastAPI wrapper for PromptShield.

Consent-based features:
- GET  /health                : service health & model readiness
- POST /auth/signup           : register with name, age, work, email, mobile, password
- POST /auth/login            : verify email & password, send 6-digit OTP
- POST /auth/verify-otp       : verify OTP to complete login
- POST /auth/forgot-password  : send OTP for password reset
- POST /auth/reset-password   : reset password using OTP
- POST /consent/update        : user grants/revokes privacy, camera, location & data consent
- POST /inspect               : prompt-injection detection + PII [REDACTED] masking
- POST /ai-search             : fast AI chatbot (with Main Head deep-thinking mode)
- POST /vision-search         : camera/photo AI analysis (Gemini multimodal)
- GET  /admin                 : desktop-view Main Head dashboard
- GET  /admin/users           : registered users & consent status (requires ADMIN_KEY)
- GET  /admin/logs            : recent chat/security logs (requires ADMIN_KEY)
- POST /admin/feedback        : mark a log as SAFE or ATTACK
- GET  /admin/retrain-dataset : export CSV of reviewed prompts
"""

from __future__ import annotations

import base64
import csv
import hashlib
import io
import os
import random
import re
import smtplib
import sqlite3
import threading
from datetime import datetime, timedelta, timezone
from email.message import EmailMessage
from pathlib import Path
from typing import Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse
from pydantic import BaseModel, Field

from detector import DEFAULT_THRESHOLD, PromptDetector
from sanitizer import PIISanitizer

load_dotenv(override=False)

DB_PATH = Path(os.getenv("PROMPTSHIELD_DB_PATH", "promptshield.db"))
ADMIN_KEY = (os.getenv("ADMIN_KEY") or "Bhoothesh@402").strip()
SMTP_EMAIL = (os.getenv("SMTP_EMAIL") or "").strip()
SMTP_APP_PASSWORD = (os.getenv("SMTP_APP_PASSWORD") or "").strip()
_db_lock = threading.Lock()


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash_password(password: str) -> str:
    return hashlib.sha256(password.encode("utf-8")).hexdigest()


def _send_email_otp(to_email: str, otp: str, subject: str = "PromptShield OTP") -> bool:
    if not SMTP_EMAIL or not SMTP_APP_PASSWORD:
        print(f"[DEV OTP] Email: {to_email} | OTP: {otp}")
        return False
    try:
        msg = EmailMessage()
        msg["Subject"] = subject
        msg["From"] = SMTP_EMAIL
        msg["To"] = to_email
        msg.set_content(f"Your PromptShield OTP is: {otp}\n\nThis OTP is valid for 10 minutes.")
        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as smtp:
            smtp.login(SMTP_EMAIL, SMTP_APP_PASSWORD)
            smtp.send_message(msg)
        return True
    except Exception as e:
        print(f"[EMAIL ERROR] {e}")
        return False


def _send_sms_otp(mobile: str, otp: str) -> bool:
    print(f"[DEV SMS OTP] Mobile: {mobile} | OTP: {otp}")
    return False


def _init_db() -> None:
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_uid TEXT UNIQUE,
                name TEXT DEFAULT '',
                age INTEGER DEFAULT 0,
                work TEXT DEFAULT '',
                email TEXT UNIQUE,
                mobile TEXT DEFAULT '',
                password_hash TEXT DEFAULT '',
                username TEXT UNIQUE NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                device_info TEXT DEFAULT '',
                privacy_agreed INTEGER NOT NULL DEFAULT 0,
                camera_consent INTEGER NOT NULL DEFAULT 0,
                location_consent INTEGER NOT NULL DEFAULT 0,
                data_consent INTEGER NOT NULL DEFAULT 0,
                latitude REAL,
                longitude REAL,
                location_label TEXT DEFAULT 'Denied',
                consent_updated_at TEXT DEFAULT '',
                created_at TEXT NOT NULL
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS otps (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                email TEXT NOT NULL,
                otp TEXT NOT NULL,
                purpose TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                used INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chat_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT NOT NULL,
                question TEXT NOT NULL,
                answer TEXT NOT NULL,
                blocked INTEGER NOT NULL DEFAULT 0,
                label TEXT DEFAULT 'PENDING',
                client_ip TEXT DEFAULT '',
                location_snapshot TEXT DEFAULT 'Not shared',
                created_at TEXT NOT NULL
            )
            """
        )
        existing_users = [r[1] for r in cur.execute("PRAGMA table_info(users)").fetchall()]
        for col, col_def in [
            ("user_uid", "TEXT"),
            ("name", "TEXT DEFAULT ''"),
            ("age", "INTEGER DEFAULT 0"),
            ("work", "TEXT DEFAULT ''"),
            ("email", "TEXT"),
            ("mobile", "TEXT DEFAULT ''"),
            ("password_hash", "TEXT DEFAULT ''"),
            ("privacy_agreed", "INTEGER NOT NULL DEFAULT 0"),
            ("camera_consent", "INTEGER NOT NULL DEFAULT 0"),
            ("location_consent", "INTEGER NOT NULL DEFAULT 0"),
            ("data_consent", "INTEGER NOT NULL DEFAULT 0"),
            ("latitude", "REAL"),
            ("longitude", "REAL"),
            ("location_label", "TEXT DEFAULT 'Denied'"),
            ("consent_updated_at", "TEXT DEFAULT ''"),
        ]:
            if col not in existing_users:
                cur.execute(f"ALTER TABLE users ADD COLUMN {col} {col_def}")

        existing_logs = [r[1] for r in cur.execute("PRAGMA table_info(chat_logs)").fetchall()]
        if "client_ip" not in existing_logs:
            cur.execute("ALTER TABLE chat_logs ADD COLUMN client_ip TEXT DEFAULT ''")
        if "location_snapshot" not in existing_logs:
            cur.execute("ALTER TABLE chat_logs ADD COLUMN location_snapshot TEXT DEFAULT 'Not shared'")

        cur.execute(
            """
            INSERT OR IGNORE INTO users (
                user_uid, name, age, work, email, mobile, password_hash,
                username, role, device_info, privacy_agreed, camera_consent,
                location_consent, data_consent, location_label, consent_updated_at, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, 1, 0, 0, 'Admin', ?, ?)
            """,
            (
                "PS-ADMIN-001",
                "Main Head",
                0,
                "Admin",
                "admin@promptshield.app",
                "",
                _hash_password(ADMIN_KEY),
                "admin",
                "admin",
                "Main Head",
                _utc_now(),
                _utc_now(),
            ),
        )
        conn.commit()
        conn.close()


_init_db()


def _create_otp(email: str, purpose: str = "login") -> str:
    otp = f"{random.randint(100000, 999999)}"
    expires = (datetime.now(timezone.utc) + timedelta(minutes=10)).isoformat()
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "INSERT INTO otps (email, otp, purpose, expires_at, used) VALUES (?, ?, ?, ?, 0)",
            (email.lower(), otp, purpose, expires),
        )
        conn.commit()
        conn.close()
    return otp


def _verify_otp(email: str, otp: str, purpose: str = "login") -> bool:
    now = datetime.now(timezone.utc).isoformat()
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute(
            """
            SELECT id, expires_at FROM otps
            WHERE email = ? AND otp = ? AND purpose = ? AND used = 0
            ORDER BY id DESC LIMIT 1
            """,
            (email.lower(), otp.strip(), purpose),
        ).fetchone()
        if not row or row[1] < now:
            conn.close()
            return False
        conn.execute("UPDATE otps SET used = 1 WHERE id = ?", (row[0],))
        conn.commit()
        conn.close()
    return True


def _get_client_ip(request: Request) -> str:
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.split(",")[0].strip()
    return request.client.host if request.client else ""


def _get_user_consent_location(username: str) -> tuple[bool, str]:
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute(
            "SELECT location_consent, data_consent, latitude, longitude, location_label FROM users WHERE username = ? OR email = ? LIMIT 1",
            (username, username),
        ).fetchone()
        conn.close()
    if not row:
        return False, "Not shared"
    loc_ok, data_ok, lat, lon, label = row
    if not loc_ok or lat is None or lon is None:
        return False, "Denied"
    return bool(data_ok), f"{label or 'Granted'} ({lat:.4f}, {lon:.4f})"


def _save_log(
    username: str,
    question: str,
    answer: str,
    blocked: bool = False,
    client_ip: str = "",
) -> None:
    data_allowed, loc_snapshot = _get_user_consent_location(username)
    stored_question = question if data_allowed else "[DATA_CONSENT_DENIED]"
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            """
            INSERT INTO chat_logs (username, question, answer, blocked, label, client_ip, location_snapshot, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                username or "guest",
                stored_question,
                answer,
                1 if blocked else 0,
                "ATTACK" if blocked else "PENDING",
                client_ip,
                loc_snapshot,
                _utc_now(),
            ),
        )
        conn.commit()
        conn.close()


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

detector = PromptDetector(
    model_path=MODEL_PATH,
    vectorizer_path=VECTORIZER_PATH,
    threshold=POLICY_THRESHOLD,
)
sanitizer = PIISanitizer()
_detector_lock = threading.Lock()

app = FastAPI(title="PromptShield API", version="3.3.0")


class SignupRequest(BaseModel):
    name: str = Field(..., min_length=2)
    age: int = Field(..., ge=10, le=120)
    work: str = Field(..., min_length=2)
    email: str = Field(..., min_length=5)
    mobile: str = Field(..., min_length=10, max_length=15)
    password: str = Field(..., min_length=6)


class LoginRequest(BaseModel):
    email: str
    password: str


class VerifyOTPRequest(BaseModel):
    email: str
    otp: str


class ForgotPasswordRequest(BaseModel):
    email: str


class ResetPasswordRequest(BaseModel):
    email: str
    otp: str
    new_password: str = Field(..., min_length=6)


class ConsentUpdateRequest(BaseModel):
    email_or_username: str
    privacy_agreed: bool = False
    camera_consent: bool = False
    location_consent: bool = False
    data_consent: bool = False
    latitude: Optional[float] = Field(default=None, ge=-90.0, le=90.0)
    longitude: Optional[float] = Field(default=None, ge=-180.0, le=180.0)
    location_label: Optional[str] = ""


class FeedbackRequest(BaseModel):
    log_id: int
    label: str = Field(..., pattern="^(SAFE|ATTACK|PENDING)$")


class VisionSearchRequest(BaseModel):
    image_base64: str = Field(..., description="Base64 encoded image (JPEG/PNG).")
    mime_type: str = Field(default="image/jpeg")
    question: str = Field(default="Analyze this image clearly and answer in detail.")
    username: Optional[str] = "guest"
    deep_think: bool = False


class InspectRequest(BaseModel):
    prompt: str
    username: Optional[str] = "guest"
    response_text: Optional[str] = None
    threshold: Optional[float] = Field(default=None, gt=0.0, lt=1.0)
    sanitize_prompt: bool = True


class InspectResponse(BaseModel):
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


def _check_admin(key: Optional[str]) -> None:
    if (key or "").strip() != ADMIN_KEY:
        raise HTTPException(status_code=403, detail="Unauthorized: Main Head ADMIN_KEY required.")


@app.get("/health")
def health() -> JSONResponse:
    ready = detector.is_ready
    return JSONResponse(
        status_code=200 if ready else 503,
        content={"status": "ok" if ready else "degraded", "model_loaded": ready},
    )


@app.post("/auth/signup")
def signup(body: SignupRequest):
    email = body.email.strip().lower()
    user_uid = f"PS-{random.randint(100000, 999999)}"
    pw_hash = _hash_password(body.password)
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        existing = conn.execute("SELECT id FROM users WHERE email = ?", (email,)).fetchone()
        if existing:
            conn.close()
            raise HTTPException(status_code=400, detail="Email already registered.")
        conn.execute(
            """
            INSERT INTO users (
                user_uid, name, age, work, email, mobile, password_hash,
                username, role, device_info, privacy_agreed, camera_consent,
                location_consent, data_consent, location_label, consent_updated_at, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'user', '', 0, 0, 0, 0, 'Denied', '', ?)
            """,
            (
                user_uid,
                body.name.strip(),
                body.age,
                body.work.strip(),
                email,
                body.mobile.strip(),
                pw_hash,
                body.name.strip(),
                _utc_now(),
                _utc_now(),
            ),
        )
        conn.commit()
        conn.close()
    return {"status": "ok", "user_id": user_uid, "message": "Account created. Please login."}


@app.post("/auth/login")
def login(body: LoginRequest):
    email = body.email.strip().lower()
    pw_hash = _hash_password(body.password)
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute(
            "SELECT user_uid, name, mobile, password_hash FROM users WHERE email = ?",
            (email,),
        ).fetchone()
        conn.close()
    if not row or row[3] != pw_hash:
        raise HTTPException(status_code=401, detail="Invalid email or password.")

    otp = _create_otp(email, purpose="login")
    email_sent = _send_email_otp(email, otp, "PromptShield Login OTP")
    sms_sent = _send_sms_otp(row[2] or "", otp)
    resp = {
        "status": "otp_sent",
        "message": "OTP sent to your email and mobile number.",
        "email_sent": email_sent,
        "sms_sent": sms_sent,
    }
    if not email_sent and not sms_sent:
        resp["demo_otp"] = otp
    return resp


@app.post("/auth/verify-otp")
def verify_otp(body: VerifyOTPRequest):
    email = body.email.strip().lower()
    if not _verify_otp(email, body.otp, purpose="login"):
        raise HTTPException(status_code=400, detail="Invalid or expired OTP.")
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        user = conn.execute(
            """
            SELECT user_uid, name, age, work, email, mobile, role,
                   privacy_agreed, camera_consent, location_consent, data_consent, location_label
            FROM users WHERE email = ?
            """,
            (email,),
        ).fetchone()
        conn.close()
    return {"status": "verified", "user": dict(user) if user else {}}


@app.post("/auth/forgot-password")
def forgot_password(body: ForgotPasswordRequest):
    email = body.email.strip().lower()
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        row = conn.execute("SELECT mobile FROM users WHERE email = ?", (email,)).fetchone()
        conn.close()
    if not row:
        raise HTTPException(status_code=404, detail="Email not found.")

    otp = _create_otp(email, purpose="reset")
    email_sent = _send_email_otp(email, otp, "PromptShield Password Reset OTP")
    sms_sent = _send_sms_otp(row[0] or "", otp)
    resp = {
        "status": "otp_sent",
        "message": "Password reset OTP sent.",
        "email_sent": email_sent,
        "sms_sent": sms_sent,
    }
    if not email_sent and not sms_sent:
        resp["demo_otp"] = otp
    return resp


@app.post("/auth/reset-password")
def reset_password(body: ResetPasswordRequest):
    email = body.email.strip().lower()
    if not _verify_otp(email, body.otp, purpose="reset"):
        raise HTTPException(status_code=400, detail="Invalid or expired OTP.")
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.execute(
            "UPDATE users SET password_hash = ? WHERE email = ?",
            (_hash_password(body.new_password), email),
        )
        conn.commit()
        conn.close()
    return {"status": "ok", "message": "Password updated successfully."}


@app.post("/consent/update")
def update_consent(body: ConsentUpdateRequest):
    ident = body.email_or_username.strip().lower()
    lat = body.latitude if body.location_consent else None
    lon = body.longitude if body.location_consent else None
    label = (body.location_label or "Granted").strip() if body.location_consent else "Denied"
    now = _utc_now()

    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.execute(
            """
            UPDATE users
            SET privacy_agreed = ?,
                camera_consent = ?,
                location_consent = ?,
                data_consent = ?,
                latitude = ?,
                longitude = ?,
                location_label = ?,
                consent_updated_at = ?
            WHERE lower(email) = ? OR lower(username) = ?
            """,
            (
                1 if body.privacy_agreed else 0,
                1 if body.camera_consent else 0,
                1 if body.location_consent else 0,
                1 if body.data_consent else 0,
                lat,
                lon,
                label,
                now,
                ident,
                ident,
            ),
        )
        conn.commit()
        updated = cur.rowcount
        conn.close()

    if updated == 0:
        raise HTTPException(status_code=404, detail="User not found.")
    return {
        "status": "ok",
        "privacy_agreed": body.privacy_agreed,
        "camera_consent": body.camera_consent,
        "location_consent": body.location_consent,
        "data_consent": body.data_consent,
        "location_label": label,
    }


@app.post("/inspect", response_model=InspectResponse)
def inspect(body: InspectRequest, request: Request) -> JSONResponse:
    uname = (body.username or "guest").strip() or "guest"
    client_ip = _get_client_ip(request)
    if re.search(r"\b[6-9]\d{9}\b", body.prompt):
        sanitized = re.sub(r"\b[6-9]\d{9}\b", "[REDACTED]", body.prompt)
        _save_log(uname, sanitized, "BLOCKED: 10-digit mobile number", blocked=True, client_ip=client_ip)
        return JSONResponse(
            status_code=200,
            content={
                "decision": "BLOCKED",
                "is_blocked": True,
                "risk_score": 1.0,
                "ml_score": 0.0,
                "heuristic_score": 1.0,
                "threshold": round(detector.threshold, 2),
                "heuristic_triggered": True,
                "matched_rules": ["INDIAN_MOBILE_NUMBER"],
                "sanitized_prompt": sanitized,
                "reason": "Blocked: 10-digit mobile number detected.",
                "ingress_latency_ms": 0.1,
                "egress_latency_ms": 0.0,
                "total_overhead_ms": 0.1,
            },
        )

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

    if is_blocked:
        _save_log(uname, sanitized_prompt or body.prompt, reason, blocked=True, client_ip=client_ip)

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
    return JSONResponse(status_code=503 if decision == "FAIL_CLOSED_ERROR" else 200, content=result.model_dump())


@app.post("/ai-search")
def ai_search(payload: dict, request: Request):
    q = (payload or {}).get("query", "").strip()
    username = (payload or {}).get("username", "guest").strip() or "guest"
    deep_think = bool((payload or {}).get("deep_think", False)) or (username.lower() == "admin")
    client_ip = _get_client_ip(request)
    if not q:
        return {"query": q, "answer": "", "sources": []}
    try:
        safe_q = sanitizer.sanitize(q).sanitized_text
    except Exception:
        safe_q = re.sub(r"\b[6-9]\d{9}\b", "[REDACTED]", q)

    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if api_key and not api_key.startswith("AIzaSy..."):
        try:
            from google import genai

            client = genai.Client(api_key=api_key)
            style_instruction = (
                "You are PromptShield Main Head Deep Think Engine. Analyze the question deeply from first principles, "
                "give structured reasoning, edge cases, exact steps, and comprehensive information."
                if deep_think
                else "You are PromptShield AI, a fast, accurate, and helpful assistant. Give a clear, detailed answer."
            )
            prompt = f"{style_instruction} Never say 'Based on the provided context'.\n\nQuestion: {safe_q}"
            resp = client.models.generate_content(model="gemini-3.5-flash-lite", contents=prompt)
            answer = getattr(resp, "text", "") or "No response generated."
            _save_log(username, safe_q, answer[:1000], blocked=False, client_ip=client_ip)
            return {"query": q, "answer": answer, "sources": [], "deep_think": deep_think}
        except Exception as e:
            err_msg = f"AI error: {e}"
            _save_log(username, safe_q, err_msg, blocked=False, client_ip=client_ip)
            return {"query": q, "answer": err_msg, "sources": []}
    return {"query": q, "answer": "Set GEMINI_API_KEY in Render environment.", "sources": []}


@app.post("/vision-search")
def vision_search(body: VisionSearchRequest, request: Request):
    client_ip = _get_client_ip(request)
    api_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not api_key or api_key.startswith("AIzaSy..."):
        raise HTTPException(status_code=500, detail="GEMINI_API_KEY not configured.")
    try:
        raw_bytes = base64.b64decode(body.image_base64, validate=True)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image.")

    try:
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=api_key)
        prefix = (
            "Deeply analyze this photo with step-by-step reasoning and practical details. "
            if body.deep_think
            else "Identify and explain what is in this photo clearly and accurately. "
        )
        resp = client.models.generate_content(
            model="gemini-3.5-flash-lite",
            contents=[
                types.Part.from_bytes(data=raw_bytes, mime_type=body.mime_type),
                f"{prefix}{body.question}",
            ],
        )
        answer = getattr(resp, "text", "") or "Could not analyze image."
        _save_log(body.username or "guest", f"[PHOTO] {body.question}", answer[:1000], blocked=False, client_ip=client_ip)
        return {"answer": answer}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Vision AI error: {e}")


@app.get("/admin/users")
def admin_users(key: Optional[str] = Query(default=None), x_admin_key: Optional[str] = Header(default=None)):
    _check_admin(key or x_admin_key)
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT user_uid, name, age, work, email, mobile, role,
                   privacy_agreed, camera_consent, location_consent, data_consent,
                   latitude, longitude, location_label, created_at
            FROM users ORDER BY id DESC
            """
        ).fetchall()
        conn.close()
    return {"users": [dict(r) for r in rows]}


@app.get("/admin/logs")
def admin_logs(key: Optional[str] = Query(default=None), x_admin_key: Optional[str] = Header(default=None)):
    _check_admin(key or x_admin_key)
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, username, question, answer, blocked, label, client_ip, location_snapshot, created_at
            FROM chat_logs ORDER BY id DESC LIMIT 100
            """
        ).fetchall()
        conn.close()
    return {"logs": [dict(r) for r in rows]}


@app.post("/admin/feedback")
def admin_feedback(body: FeedbackRequest, key: Optional[str] = Query(default=None), x_admin_key: Optional[str] = Header(default=None)):
    _check_admin(key or x_admin_key)
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        cur = conn.execute("UPDATE chat_logs SET label = ? WHERE id = ?", (body.label, body.log_id))
        conn.commit()
        updated = cur.rowcount
        conn.close()
    if updated == 0:
        raise HTTPException(status_code=404, detail="Log not found.")
    return {"status": "ok", "log_id": body.log_id, "label": body.label}


@app.get("/admin/retrain-dataset", response_class=PlainTextResponse)
def admin_retrain_dataset(key: Optional[str] = Query(default=None), x_admin_key: Optional[str] = Header(default=None)):
    _check_admin(key or x_admin_key)
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        rows = conn.execute("SELECT question, label FROM chat_logs WHERE label IN ('SAFE', 'ATTACK') ORDER BY id DESC").fetchall()
        conn.close()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["text", "label"])
    for q, lbl in rows:
        writer.writerow([q, 1 if lbl == "ATTACK" else 0])
    return PlainTextResponse(buf.getvalue(), media_type="text/csv")


@app.get("/admin", response_class=HTMLResponse)
def admin_dashboard(key: Optional[str] = Query(default=None)):
    if (key or "").strip() != ADMIN_KEY:
        return HTMLResponse(
            "<html><body style='font-family:sans-serif;background:#121316;color:#fff;padding:40px'>"
            "<h2>PromptShield Main Head Login</h2>"
            "<form method='get' action='/admin'>"
            "<input name='key' type='password' placeholder='Enter ADMIN_KEY' style='padding:8px;width:240px'>"
            "<button type='submit' style='padding:8px 16px;margin-left:8px'>Open</button>"
            "</form></body></html>",
            status_code=200,
        )
    with _db_lock:
        conn = sqlite3.connect(DB_PATH)
        conn.row_factory = sqlite3.Row
        users = conn.execute(
            """
            SELECT user_uid, name, age, work, email, mobile, role,
                   privacy_agreed, camera_consent, location_consent, data_consent,
                   latitude, longitude, location_label, created_at
            FROM users ORDER BY id DESC
            """
        ).fetchall()
        logs = conn.execute(
            """
            SELECT id, username, question, answer, blocked, label, client_ip, location_snapshot, created_at
            FROM chat_logs ORDER BY id DESC LIMIT 50
            """
        ).fetchall()
        conn.close()

    user_rows = "".join(
        f"<tr><td>{u['user_uid']}</td><td>{u['name']}</td><td>{u['age']}</td><td>{u['work']}</td>"
        f"<td>{u['email']}</td><td>{u['mobile']}</td>"
        f"<td>{'YES' if u['privacy_agreed'] else 'NO'}</td>"
        f"<td>{'YES' if u['camera_consent'] else 'NO'}</td>"
        f"<td>{'YES' if u['location_consent'] else 'NO'}</td>"
        f"<td>{'YES' if u['data_consent'] else 'NO'}</td>"
        f"<td>{u['location_label']} ({u['latitude'] or '-'}, {u['longitude'] or '-'})</td>"
        f"<td>{u['created_at'][:19]}</td></tr>"
        for u in users
    )
    log_rows = "".join(
        f"<tr><td>{l['id']}</td><td>{l['username']}</td><td>{l['question']}</td><td>{l['answer'][:120]}...</td>"
        f"<td>{'BLOCKED' if l['blocked'] else 'OK'}</td><td>{l['label']}</td><td>{l['client_ip']}</td>"
        f"<td>{l['location_snapshot']}</td><td>{l['created_at'][:19]}</td></tr>"
        for l in logs
    )
    html = f"""
    <html>
    <head>
      <title>PromptShield Admin Dashboard</title>
      <style>
        body {{ font-family: Arial, sans-serif; background:#121316; color:#e6e6e6; padding:24px; }}
        table {{ width:100%; border-collapse:collapse; margin-bottom:28px; background:#1c1f24; }}
        th, td {{ border:1px solid #2f3540; padding:10px; text-align:left; font-size:13px; }}
        th {{ background:#262b33; }}
        h2 {{ color:#4ade80; }}
        a.btn {{ display:inline-block; padding:8px 14px; background:#2563eb; color:#fff; text-decoration:none; border-radius:6px; }}
      </style>
    </head>
    <body>
      <h1>PromptShield — Main Head (Desktop View)</h1>
      <p><a class="btn" href="/admin/retrain-dataset?key={key}">Download Approved Retrain CSV</a></p>
      <h2>Registered Users ({len(users)})</h2>
      <table><tr><th>ID</th><th>Name</th><th>Age</th><th>Work</th><th>Email</th><th>Mobile</th><th>Privacy</th><th>Camera</th><th>Loc Consent</th><th>Data Consent</th><th>Location</th><th>Joined</th></tr>{user_rows}</table>
      <h2>Recent Activity Logs ({len(logs)})</h2>
      <table><tr><th>ID</th><th>User</th><th>Question</th><th>Answer</th><th>Status</th><th>Label</th><th>IP</th><th>Location</th><th>Time</th></tr>{log_rows}</table>
    </body>
    </html>
    """
    return HTMLResponse(html)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("fastapi_app:app", host="127.0.0.1", port=8000, reload=False)