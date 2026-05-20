"""Environment configuration, paths, and API key validation."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Local persistence paths (relative to project root)
STORAGE_DIR = Path("storage")
LOG_DIR = Path("logs")

_ENV_LOADED = False

MISSING_OPENAI_API_KEY_MESSAGE = (
    "OpenAI API key not configured. "
    "Copy `.env.example` to `.env` in the project root, set `OPENAI_API_KEY`, "
    "then restart the app with `streamlit run app.py`."
)


def load_env() -> None:
    """Load variables from `.env` once per process."""
    global _ENV_LOADED
    if not _ENV_LOADED:
        load_dotenv()
        _ENV_LOADED = True


def ensure_project_dirs() -> None:
    """Create local storage and log directories if missing."""
    STORAGE_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)


def get_openai_api_key() -> str | None:
    """Return a trimmed OpenAI API key from the environment, or None if missing."""
    load_env()
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return key or None


def require_openai_api_key() -> str:
    """Return the OpenAI API key or raise ValueError with a user-safe message."""
    key = get_openai_api_key()
    if not key:
        raise ValueError(MISSING_OPENAI_API_KEY_MESSAGE)
    return key
