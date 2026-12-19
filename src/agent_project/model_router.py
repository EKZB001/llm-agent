"""Model selection, live discovery, and quota-fallback routing helpers."""

from __future__ import annotations

import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

CURATED_MODELS: List[Dict[str, str]] = [
    {
        "id": "gemini-3.5-flash-lite",
        "label": "Gemini 3.5 Flash-Lite",
        "tier": "Default · High Quota",
        "description": "Fast daily-driver model with generous free-tier quota and lowest cost.",
    },
    {
        "id": "gemini-3-flash-preview",
        "label": "Gemini 3 Flash Preview",
        "tier": "Backup · Balanced",
        "description": "Active live fallback model with strong multimodal reasoning.",
    },
    {
        "id": "gemini-3.6-flash",
        "label": "Gemini 3.6 Flash",
        "tier": "Thinking · Slower",
        "description": "Reasoning model with higher latency and smaller RPD quota; Flash-Lite is faster for tool loops.",
    },
]


_NON_CHAT_MODEL_HINTS = (
    "embedding",
    "embed",
    "whisper",
    "tts",
    "dall-e",
    "rerank",
    "moderation",
    "imagen",
    "veo",
    "aqa",
    "lyria",
)

_DISCOVERY_LOCK = threading.Lock()
_CACHED_ENDPOINT_MODELS: Dict[str, List[str]] = {}


def get_default_model() -> str:
    """Return the configured default model identifier from environment."""
    return os.getenv("MODEL_NAME", "gemini-3.5-flash-lite")


def get_curated_model_ids() -> List[str]:
    """Return ordered list of curated MacroTrack model IDs."""
    return [entry["id"] for entry in CURATED_MODELS]


def is_google_gemini_endpoint(
    base_url: Optional[str] = None,
    model_name: Optional[str] = None,
    provider: Optional[str] = None,
) -> bool:
    """Detect whether the active config targets Google AI Studio / Gemini rather than a custom/local endpoint."""
    eff_url = (
        base_url
        if base_url is not None
        else (os.getenv("MODEL_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "")
    ).strip().lower()
    if eff_url and "generativelanguage.googleapis.com" not in eff_url:
        return False

    eff_prov = (
        provider if provider is not None else os.getenv("MODEL_PROVIDER", "")
    ).strip().lower()
    if eff_prov and "google" not in eff_prov and "gemini" not in eff_prov:
        return False

    eff_model = (
        model_name if model_name is not None else os.getenv("MODEL_NAME", "")
    ).strip().lower()
    if eff_model and "gemini" not in eff_model:
        return False

    return True


def _is_chat_candidate_id(model_id: str, *, is_google: bool) -> bool:
    """Filter out non-chat utility models; restrict Google list to flash/pro chat variants."""
    low = model_id.strip().lower()
    if not low or any(hint in low for hint in _NON_CHAT_MODEL_HINTS):
        return False
    if is_google:
        return "gemini" in low and ("flash" in low or "pro" in low)
    return True


def build_candidate_models(
    preferred_model: Optional[str] = None,
    fallback_models: Optional[Sequence[str]] = None,
    auto_fallback: bool = True,
) -> List[str]:
    """Build ordered, deduplicated list of models to try for a request."""
    primary = (preferred_model or get_default_model()).strip()
    ordered: List[str] = [primary]
    if not auto_fallback:
        return ordered

    if fallback_models is not None:
        pool = list(fallback_models)
    elif is_google_gemini_endpoint(model_name=primary):
        pool = get_curated_model_ids()
    else:
        eff_url = (os.getenv("MODEL_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "").strip() or "__default__"
        with _DISCOVERY_LOCK:
            pool = list(_CACHED_ENDPOINT_MODELS.get(eff_url, []))

    for candidate in pool:
        cand = candidate.strip()
        if cand and cand not in ordered:
            ordered.append(cand)
    return ordered


def is_quota_error(exc: Exception) -> bool:
    """Detect API rate-limit or daily-quota exhaustion errors."""
    if getattr(exc, "status_code", None) == 429:
        return True
    msg = str(exc).lower()
    return "429" in msg or "resource_exhausted" in msg or "quota" in msg


def is_model_unavailable_error(exc: Exception) -> bool:
    """Detect missing, deprecated, or retired model errors that should fail over immediately."""
    if getattr(exc, "status_code", None) == 404:
        return True
    msg = str(exc).lower()
    return (
        "404" in msg
        or "model not found" in msg
        or "not_found" in msg
        or "no longer available" in msg
    )


def is_transient_or_fallback_error(exc: Exception) -> bool:
    """Detect errors that merit retry or switching to a fallback model."""
    status_code = getattr(exc, "status_code", None)
    if status_code in (404, 429, 503, 504):
        return True
    msg = str(exc).lower()
    return (
        is_quota_error(exc)
        or is_model_unavailable_error(exc)
        or "503" in msg
        or "overloaded" in msg
        or "unavailable" in msg
    )


def call_chat_completion_with_fallback(
    client: Any,
    *,
    preferred_model: Optional[str] = None,
    fallback_models: Optional[Sequence[str]] = None,
    auto_fallback: bool = True,
    retries_per_model: Optional[int] = None,
    sleep_fn: Optional[Callable[[float], None]] = None,
    **create_kwargs: Any,
) -> Tuple[Any, str]:
    """Call OpenAI-compatible chat completions with automatic model fallback on quota/503."""
    candidates = build_candidate_models(
        preferred_model=preferred_model,
        fallback_models=fallback_models,
        auto_fallback=auto_fallback,
    )
    has_fallbacks = len(candidates) > 1
    max_attempts = retries_per_model if retries_per_model is not None else (2 if has_fallbacks else 4)
    do_sleep = sleep_fn or time.sleep

    last_err: Optional[Exception] = None
    for idx, candidate_model in enumerate(candidates):
        has_next_candidate = idx < len(candidates) - 1
        call_kwargs = dict(create_kwargs)
        call_kwargs["model"] = candidate_model

        for attempt in range(max_attempts):
            try:
                response = client.chat.completions.create(**call_kwargs)
                return response, candidate_model
            except Exception as exc:
                last_err = exc
                if not is_transient_or_fallback_error(exc):
                    raise

                # Fail over immediately on 429/quota if another model pool is available
                if is_quota_error(exc) and has_next_candidate:
                    next_model = candidates[idx + 1]
                    print(
                        f"  [Model Router] Quota exhausted on '{candidate_model}'. "
                        f"Falling back to '{next_model}'..."
                    )
                    break

                if is_model_unavailable_error(exc):
                    if has_next_candidate:
                        print(
                            f"  [Model Router] Model '{candidate_model}' unavailable (404). "
                            f"Skipping to '{candidates[idx + 1]}'..."
                        )
                        break
                    raise

                if attempt + 1 < max_attempts:
                    wait_time = 15 if is_quota_error(exc) else 3 * (attempt + 1)
                    print(
                        f"  [API Retry] Rate limit / API overload on '{candidate_model}'. "
                        f"Waiting {wait_time}s (attempt {attempt + 1}/{max_attempts})..."
                    )
                    do_sleep(wait_time)
                    continue

                if has_next_candidate:
                    print(
                        f"  [Model Router] Retries exhausted on '{candidate_model}'. "
                        f"Switching to '{candidates[idx + 1]}'..."
                    )
                    break

    raise last_err or RuntimeError("Unknown API invocation error.")


def discover_available_models(
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Return available model options for Google AI Studio or custom/local OpenAI-compatible servers."""
    default_id = get_default_model().strip()
    explicit_model_env = "MODEL_NAME" in os.environ and bool(os.getenv("MODEL_NAME", "").strip())
    effective_key = api_key if api_key is not None else (os.getenv("MODEL_API_KEY") or os.getenv("OPENAI_API_KEY") or "")
    effective_url = base_url if base_url is not None else (os.getenv("MODEL_BASE_URL") or os.getenv("OPENAI_BASE_URL"))
    clean_url = (effective_url or "").strip()
    is_google = is_google_gemini_endpoint(
        base_url=clean_url,
        model_name=default_id if explicit_model_env else "",
    )

    live_ids: List[str] = []
    live_error: Optional[str] = None
    should_query_live = (bool(effective_key) and effective_key != "mock-key") or bool(clean_url)

    if should_query_live:
        try:
            from agent_project.config import get_openai_client

            client = get_openai_client(
                api_key=effective_key or "local-key",
                base_url=clean_url or None,
                timeout=3.0,
            )
            listed = client.models.list()
            for item in getattr(listed, "data", []) or []:
                raw_id = str(getattr(item, "id", "") or "").strip()
                mid = raw_id[len("models/"):] if raw_id.startswith("models/") else raw_id
                if _is_chat_candidate_id(mid, is_google=is_google):
                    live_ids.append(mid)
        except Exception as exc:
            live_error = str(exc)

    unique_live = list(dict.fromkeys(live_ids)) if not is_google else sorted(set(live_ids))
    with _DISCOVERY_LOCK:
        _CACHED_ENDPOINT_MODELS[clean_url or "__default__"] = list(unique_live)

    if is_google:
        models = [dict(m) for m in CURATED_MODELS]
        known_ids = {m["id"] for m in models}
        if default_id and default_id not in known_ids:
            models.insert(
                0,
                {
                    "id": default_id,
                    "label": default_id,
                    "tier": "Configured Default",
                    "description": "Active MODEL_NAME from .env configuration.",
                },
            )
            known_ids.add(default_id)
        for mid in unique_live:
            if mid not in known_ids:
                models.append(
                    {
                        "id": mid,
                        "label": mid,
                        "tier": "Provider Listed",
                        "description": "Discovered dynamically from connected endpoint.",
                    }
                )
                known_ids.add(mid)
    else:
        has_custom_non_gemini_default = explicit_model_env and not default_id.lower().startswith("gemini-")
        if unique_live and default_id not in unique_live and not has_custom_non_gemini_default:
            default_id = unique_live[0]
        models = []
        known_ids = set()
        if default_id and (has_custom_non_gemini_default or not unique_live or default_id in unique_live):
            models.append(
                {
                    "id": default_id,
                    "label": default_id,
                    "tier": "Configured Default" if has_custom_non_gemini_default else "Provider Listed",
                    "description": "Active model on connected endpoint.",
                }
            )
            known_ids.add(default_id)
        for mid in unique_live:
            if mid not in known_ids:
                models.append(
                    {
                        "id": mid,
                        "label": mid,
                        "tier": "Provider Listed",
                        "description": "Discovered dynamically from connected endpoint.",
                    }
                )
                known_ids.add(mid)

    return {
        "default_model": default_id,
        "models": models,
        "live_discovery": bool(unique_live),
        "live_error": live_error,
        "provider_kind": "google" if is_google else "custom",
    }
