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
            WHERE email = ? AND otp = ? AND purpose = ? AND used =