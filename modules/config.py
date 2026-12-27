"""Shared configuration helpers.

The Gemini API key can come from either:
- a local ``.env`` file / environment variable (local development), or
- Streamlit Community Cloud Secrets (``st.secrets``) when deployed.

Model availability varies by API key/project and Google retires model
names over time, so the model is resolved at runtime: on first use we
list the models the key can actually access (``genai.list_models``),
prefer the newest generateContent-capable Gemini Flash model, and cache
the choice. If listing fails, or a candidate returns NotFound, we walk
a static fallback chain before giving up with a friendly error.
"""

import os
import re

from dotenv import load_dotenv

load_dotenv()


def get_google_api_key():
    """Return the Gemini API key from env/.env, else Streamlit Secrets."""
    key = os.getenv("GOOGLE_API_KEY")
    if key:
        return key
    try:
        import streamlit as st

        return st.secrets.get("GOOGLE_API_KEY")
    except Exception:
        # No secrets file locally / not running under Streamlit.
        return None


# Static fallback chain, tried in order when model discovery fails or a
# discovered candidate returns NotFound.
FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-flash-latest",
]

# Kept for backwards compatibility / documentation.
GEMINI_MODEL = FALLBACK_MODELS[0]

MISSING_KEY_MESSAGE = (
    "⚠️ Gemini API key missing. Add GOOGLE_API_KEY to your .env file "
    "(local) or Streamlit Secrets (deployed) and restart the app."
)

# Runtime caches (per process). _candidate_models is the ordered list to
# try; _resolved_model is the first model that answered successfully;
# _failed_models are candidates that returned NotFound and are skipped.
_candidate_models = None
_resolved_model = None
_failed_models = set()


def _reset_model_cache():
    """Clear runtime model caches (used by tests)."""
    global _candidate_models, _resolved_model
    _candidate_models = None
    _resolved_model = None
    _failed_models.clear()


def _is_not_found(exc):
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return "notfound" in name or "404" in text or "not found" in text


def _flash_sort_key(name):
    """Sort key preferring newest stable, non-lite Flash models first."""
    lowered = name.lower()
    match = re.search(r"gemini-(\d+)(?:\.(\d+))?", lowered)
    if match:
        version = (int(match.group(1)), int(match.group(2) or 0))
    elif "latest" in lowered:
        version = (999, 0)  # alias tracks newest, but prefer explicit below
    else:
        version = (0, 0)
    is_preview = 1 if ("preview" in lowered or "exp" in lowered) else 0
    is_lite = 1 if "lite" in lowered else 0
    # Ascending sort: explicit >=2.x newest first, then the "latest"
    # alias, then older explicit versions.
    if "latest" in lowered:
        bucket, version = 1, (0, 0)
    elif version >= (2, 0):
        bucket = 0
    else:
        bucket = 2
    return (bucket, -version[0], -version[1], is_preview, is_lite, lowered)


def _discover_models(genai):
    """Return ordered generateContent-capable Gemini Flash model names."""
    discovered = []
    for model in genai.list_models():
        name = getattr(model, "name", "") or ""
        short = name.removeprefix("models/")
        methods = getattr(model, "supported_generation_methods", None) or []
        if "generateContent" not in methods:
            continue
        lowered = short.lower()
        if "gemini" not in lowered or "flash" not in lowered:
            continue
        if short not in discovered:
            discovered.append(short)
    discovered.sort(key=_flash_sort_key)
    return discovered


def get_candidate_models(genai=None):
    """Ordered model candidates: discovered first, then fallbacks.

    Discovery runs once per process and is cached. If listing fails or
    finds nothing usable, the static fallback chain is used.
    """
    global _candidate_models
    if _candidate_models is not None:
        return list(_candidate_models)

    candidates = []
    try:
        if genai is None:
            import google.generativeai as genai
        genai.configure(api_key=get_google_api_key())
        candidates = _discover_models(genai)
    except Exception:
        candidates = []

    for fallback in FALLBACK_MODELS:
        if fallback not in candidates:
            candidates.append(fallback)

    _candidate_models = candidates
    return list(candidates)


def friendly_gemini_error(exc):
    """Map a Gemini SDK exception to a user-friendly message.

    Never surfaces the raw exception/traceback in the UI.
    """
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if _is_not_found(exc):
        return (
            "⚠️ The AI model is currently unavailable (the configured "
            "model may have been retired). Please try again later."
        )
    if "resourceexhausted" in name or "429" in text or "quota" in text or "rate limit" in text:
        return (
            "⚠️ The AI service quota/rate limit has been reached. "
            "Please wait a little and try again."
        )
    if (
        "unauthenticated" in name
        or "permissiondenied" in name
        or "api_key_invalid" in text
        or "api key not valid" in text
        or "invalid api key" in text
    ):
        return (
            "⚠️ The Gemini API key appears to be invalid. Please check "
            "GOOGLE_API_KEY in your .env file (local) or Streamlit "
            "Secrets (deployed)."
        )
    if (
        "deadlineexceeded" in name
        or "serviceunavailable" in name
        or "503" in text
        or "timed out" in text
        or "timeout" in text
    ):
        return "⚠️ The AI service is temporarily unavailable. Please try again in a moment."
    if "invalidargument" in name or "400" in text:
        return (
            "⚠️ The AI service could not process that request. "
            "Try a shorter input or a different file."
        )
    return "⚠️ Something went wrong while contacting the AI service. Please try again."


def generate_text(content, genai=None):
    """Generate text, discovering/falling back across models as needed.

    On NotFound for a candidate, the next candidate is tried
    automatically. Other errors (quota, invalid key, ...) stop
    immediately with a friendly message. The first model that answers
    is cached and tried first on subsequent calls.
    """
    global _resolved_model
    if not get_google_api_key():
        return MISSING_KEY_MESSAGE
    if genai is None:
        import google.generativeai as genai
    genai.configure(api_key=get_google_api_key())

    candidates = get_candidate_models(genai=genai)
    if _resolved_model and _resolved_model in candidates:
        candidates.remove(_resolved_model)
        candidates.insert(0, _resolved_model)

    last_exc = None
    for name in candidates:
        if name in _failed_models:
            continue
        try:
            model = genai.GenerativeModel(model_name=name)
            response = model.generate_content(content)
            _resolved_model = name
            return response.text.strip()
        except Exception as exc:
            last_exc = exc
            if _is_not_found(exc):
                _failed_models.add(name)
                if _resolved_model == name:
                    _resolved_model = None
                continue
            return friendly_gemini_error(exc)
    if last_exc is not None:
        return friendly_gemini_error(last_exc)
    return friendly_gemini_error(RuntimeError("no model candidates"))


def safe_generate_text(model_or_content, content=None, genai=None):
    """Backwards-compatible wrapper.

    Old call style: safe_generate_text(model, content) — the passed
    model is ignored in favour of runtime discovery/fallback.
    New call style: safe_generate_text(content).
    """
    if content is None:
        content = model_or_content
    return generate_text(content, genai=genai)
