"""Application configuration, read from environment variables (optionally a .env file)."""
from __future__ import annotations

import os
import secrets
from datetime import timedelta
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

try:  # python-dotenv is optional; it only loads a local .env file if present.
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:  # pragma: no cover
    pass


def resolve_path(path: str) -> str:
    """Resolve ``path`` relative to the project root unless it is already absolute."""
    p = Path(path)
    return str(p if p.is_absolute() else PROJECT_ROOT / p)


class Config:
    """Default configuration. Every value can be overridden with an environment variable."""

    # A random key is generated when SECRET_KEY is unset: fine for local use,
    # but sessions will not survive a restart. Always set it in production.
    SECRET_KEY: str = os.environ.get("SECRET_KEY") or secrets.token_hex(32)
    PERMANENT_SESSION_LIFETIME = timedelta(minutes=30)
    SESSION_COOKIE_SAMESITE = "Lax"
    MAX_CONTENT_LENGTH = 10 * 1024 * 1024  # 10 MB upload limit

    MODEL_PATH: str = resolve_path(os.environ.get("MODEL_PATH", "models/final_model.keras"))
    DATABASE_PATH: str = resolve_path(os.environ.get("DATABASE_PATH", "instance/app.db"))

    GROQ_API_KEY: str | None = os.environ.get("GROQ_API_KEY")
    LLM_MODEL: str = os.environ.get("LLM_MODEL", "llama-3.3-70b-versatile")

    SMTP_SERVER: str = os.environ.get("SMTP_SERVER", "smtp.gmail.com")
    SMTP_PORT: int = int(os.environ.get("SMTP_PORT", "587"))
    SMTP_USER: str | None = os.environ.get("SMTP_USER")
    SMTP_PASSWORD: str | None = os.environ.get("SMTP_PASSWORD")
