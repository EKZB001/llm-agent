"""Centralized environment configuration, timestamps, and cached OpenAI clients."""

from __future__ import annotations

import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, Optional

from dotenv import load_dotenv
from openai import OpenAI

PROJECT_ROOT = Path(__file__).resolve().parents[2]
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

API_KEY = os.getenv("MODEL_API_KEY") or os.getenv("OPENAI_API_KEY") or "mock-key"
BASE_URL = os.getenv("MODEL_BASE_URL") or os.getenv("OPENAI_BASE_URL")
MODEL_NAME = os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")
VISION_MODEL_NAME = os.getenv("VISION_MODEL_NAME") or MODEL_NAME
MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "google-ai-studio")

_CLIENT_LOCK = threading.Lock()
_CACHED_CLIENTS: Dict[tuple[str, str, float], OpenAI] = {}


def utc_timestamp() -> str:
    """Return current UTC time formatted as ISO-8601 (`YYYY-MM-DDTHH:MM:SSZ`)."""
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def get_openai_client(
    *,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: float = 45.0,
    client_cls: Optional[type[Any]] = None,
) -> Any:
    """Return a cached OpenAI-compatible client (or fresh instance if custom client_cls passed)."""
    eff_key = api_key if api_key is not None else API_KEY
    eff_url = base_url if base_url is not None else BASE_URL
    if client_cls is not None and client_cls is not OpenAI:
        return client_cls(api_key=eff_key, base_url=eff_url, timeout=timeout)

    cache_key = (eff_key, eff_url or "", float(timeout))
    with _CLIENT_LOCK:
        client = _CACHED_CLIENTS.get(cache_key)
        if client is None:
            client = OpenAI(api_key=eff_key, base_url=eff_url, timeout=timeout)
            _CACHED_CLIENTS[cache_key] = client
        return client
