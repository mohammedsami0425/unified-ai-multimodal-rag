"""Shared configuration helpers.

The Gemini API key can come from either:
- a local ``.env`` file / environment variable (local development), or
- Streamlit Community Cloud Secrets (``st.secrets``) when deployed.

Model availability varies by API key/project and Google retires model
names over time, so the model is resolved at runtime: on first use we
list the models the key can actually access (``genai.list_models``),
prefer the newest stable generateContent-capable Gemini Flash *text*
model (TTS/image/audio/live/embedding/etc. excluded), and cache
the choice. If listing fails, or a candidate returns NotFound /
DeadlineExceeded (504) / ServiceUnavailable (503) / a timeout, we walk
a static fallback chain before giving up with a friendly error.
"""

import inspect
import os
import re
import sys
import threading
import time

from dotenv import load_dotenv

load_dotenv()


def _log_failure(stage, exc, model=None, api_key=None):
    """Log a failure to stderr for Streamlit Cloud logs.

    Includes stage, model candidate, exception class and message.
    The API key is never logged: if it (or a key-shaped token) appears
    inside an exception message it is redacted first.
    """
    message = str(exc)
    if api_key:
        message = message.replace(str(api_key), "<redacted>")
    message = re.sub(r"AIza[0-9A-Za-z_\-]{10,}", "<redacted>", message)
    message = re.sub(r"AQ\.[0-9A-Za-z_\-]{10,}", "<redacted>", message)
    print(
        f"[gemini] {stage} failed"
        + (f" model={model}" if model else "")
        + f" error={type(exc).__name__}: {message}",
        file=sys.stderr,
        flush=True,
    )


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
# discovered candidate fails transiently (NotFound/504/503/timeout).
FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-flash-latest",
]

# Kept for backwards compatibility / documentation.
GEMINI_MODEL = FALLBACK_MODELS[0]

# Hard bounds so a hung SDK call can never leave the UI spinning
# indefinitely. Discovery gets a short budget and falls back at once on
# timeout/failure; each generate attempt is capped, at most
# MAX_CANDIDATES_PER_CALL models are tried, and the whole call
# (discovery + attempts) is bounded by TOTAL_TIMEOUT_SECONDS.
DISCOVERY_TIMEOUT_SECONDS = 8.0
GENERATE_TIMEOUT_SECONDS = 25.0
TOTAL_TIMEOUT_SECONDS = 55.0
MAX_CANDIDATES_PER_CALL = 4

MISSING_KEY_MESSAGE = (
    "⚠️ Gemini API key missing. Add GOOGLE_API_KEY to your .env file "
    "(local) or Streamlit Secrets (deployed) and restart the app."
)

# Runtime caches (per process). _candidate_models is the ordered list to
# try; _resolved_model is the first model that answered successfully;
# _failed_models are candidates that failed (NotFound/504/503/timeout/
# incompatible) and are skipped for the rest of the process.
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


def _is_transient(exc):
    """Errors worth retrying on the next candidate model.

    DeadlineExceeded (504) and ServiceUnavailable (503) are per-model /
    per-request conditions: another Flash model may answer fine, so
    they fall through exactly like NotFound instead of failing the
    whole call. Quota (429) and invalid-key errors are NOT transient
    here — they would fail identically on every candidate.
    """
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "resourceexhausted" in name or "429" in text or "quota" in text:
        return False
    return (
        _is_timeout(exc)
        or "deadlineexceeded" in name
        or "serviceunavailable" in name
        or "504" in text
        or "503" in text
        or "deadline exceeded" in text
        or "service unavailable" in text
        # Non-text model slipped through discovery (e.g. TTS reply
        # has no .text / inline_data mismatch): incompatible model,
        # try the next candidate rather than failing the call.
        or "inline_data" in text
    )


# Model-name fragments for non-text modalities. These models may list
# generateContent yet cannot answer a text chat (TTS returns audio and
# blows up on response.text with an inline_data ValueError; image /
# video / live / embedding models are likewise wrong here), so they
# are excluded from discovery outright.
NON_TEXT_MODEL_FRAGMENTS = (
    "tts",
    "image",
    "audio",
    "embedding",
    "live",
    "veo",
    "imagen",
    "lyria",
    "transcribe",
    "omni",
)


def _is_text_flash_model(short_name):
    lowered = short_name.lower()
    if "gemini" not in lowered or "flash" not in lowered:
        return False
    return not any(fragment in lowered for fragment in NON_TEXT_MODEL_FRAGMENTS)


def _accepts_request_options(func):
    """True if ``func`` can take a ``request_options`` keyword."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    if "request_options" in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _call_with_timeout(func, timeout, description):
    """Run ``func()`` in a daemon thread, giving up after ``timeout``.

    The SDK's own request timeout is also passed where supported, but
    this is the hard bound: even if the SDK retries or blocks in a way
    its timeout does not interrupt, the caller unblocks on schedule
    (the abandoned daemon thread cannot keep the UI waiting).
    """
    if timeout is None or timeout <= 0:
        raise TimeoutError(f"{description} timed out")
    result = {}

    def runner():
        try:
            result["value"] = func()
        except BaseException as exc:  # surfaced to caller below
            result["error"] = exc

    thread = threading.Thread(target=runner, daemon=True)
    thread.start()
    thread.join(timeout)
    if thread.is_alive():
        raise TimeoutError(f"{description} timed out after {timeout:.0f}s")
    if "error" in result:
        raise result["error"]
    return result.get("value")


def _is_timeout(exc):
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return (
        isinstance(exc, TimeoutError)
        or "deadlineexceeded" in name
        or "timed out" in text
        or "timeout" in text
    )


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


def _list_models(genai, timeout):
    """List models, passing the SDK request timeout if supported."""
    if _accepts_request_options(genai.list_models):
        return list(genai.list_models(request_options={"timeout": timeout}))
    return list(genai.list_models())


def _discover_models(genai, timeout=DISCOVERY_TIMEOUT_SECONDS):
    """Return ordered generateContent-capable Gemini Flash model names.

    Listing (including lazy pagination) runs under a hard timeout; on
    timeout/failure the caller falls back to the static chain at once.
    """
    listed = _call_with_timeout(
        lambda: _list_models(genai, timeout), timeout, "model discovery"
    )
    discovered = []
    for model in listed:
        name = getattr(model, "name", "") or ""
        short = name.removeprefix("models/")
        methods = getattr(model, "supported_generation_methods", None) or []
        if "generateContent" not in methods:
            continue
        if not _is_text_flash_model(short):
            continue
        if short not in discovered:
            discovered.append(short)
    discovered.sort(key=_flash_sort_key)
    return discovered


def get_candidate_models(genai=None, deadline=None, api_key=None):
    """Ordered model candidates: discovered first, then fallbacks.

    Discovery runs once per process and is cached. If listing fails,
    times out, or finds nothing usable, the static fallback chain is
    used immediately. ``deadline`` (monotonic) caps how long discovery
    may spend so the caller's total budget is respected.
    """
    global _candidate_models
    if _candidate_models is not None:
        return list(_candidate_models)

    timeout = DISCOVERY_TIMEOUT_SECONDS
    if deadline is not None:
        timeout = min(timeout, deadline - time.monotonic())

    candidates = []
    try:
        if timeout <= 0:
            raise TimeoutError("model discovery skipped: no time budget left")
        if genai is None:
            import google.generativeai as genai
        # Key is resolved by the caller on the main (Streamlit script)
        # thread and passed in explicitly; never read st.secrets from
        # the discovery worker thread.
        if api_key is None:
            api_key = get_google_api_key()
        genai.configure(api_key=api_key)
        candidates = _discover_models(genai, timeout=timeout)
    except Exception as exc:
        _log_failure("model discovery", exc, api_key=api_key)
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
    if _is_timeout(exc):
        return (
            "⚠️ The AI service took too long to respond and the request "
            "timed out. Please try again in a moment."
        )
    if "serviceunavailable" in name or "503" in text:
        return "⚠️ The AI service is temporarily unavailable. Please try again in a moment."
    if "invalidargument" in name or "400" in text:
        return (
            "⚠️ The AI service could not process that request. "
            "Try a shorter input or a different file."
        )
    return (
        "⚠️ Something went wrong while contacting the AI service "
        f"({type(exc).__name__}). Please try again."
    )


def _generate_once(genai, name, content, timeout):
    """One generate attempt under a hard timeout; returns reply text."""
    model = genai.GenerativeModel(model_name=name)

    def call():
        if _accepts_request_options(model.generate_content):
            response = model.generate_content(
                content, request_options={"timeout": timeout}
            )
        else:
            response = model.generate_content(content)
        return response.text.strip()

    return _call_with_timeout(call, timeout, f"generate_content ({name})")


def generate_text(content, genai=None):
    """Generate text, discovering/falling back across models as needed.

    On NotFound, DeadlineExceeded (504), ServiceUnavailable (503),
    a timeout, or an incompatible-model error for a candidate,
    the next candidate is tried automatically, up to
    MAX_CANDIDATES_PER_CALL attempts. Other errors (quota, invalid
    key, ...) stop immediately with a friendly message. The first
    model that answers is cached and tried first on subsequent calls.

    Every stage is time-bounded: discovery, each attempt, and the
    whole call (TOTAL_TIMEOUT_SECONDS), so the UI can never spin
    indefinitely on a hung SDK call.
    """
    global _resolved_model
    # Resolve the key exactly once, here on the calling (Streamlit
    # script) thread, and pass it explicitly onwards. Worker threads
    # spawned for timeouts must never touch st.secrets.
    api_key = get_google_api_key()
    if not api_key:
        return MISSING_KEY_MESSAGE
    if genai is None:
        import google.generativeai as genai
    try:
        genai.configure(api_key=api_key)
    except Exception as exc:
        _log_failure("configure", exc, api_key=api_key)
        return friendly_gemini_error(exc)

    deadline = time.monotonic() + TOTAL_TIMEOUT_SECONDS
    candidates = get_candidate_models(genai=genai, deadline=deadline, api_key=api_key)
    if _resolved_model and _resolved_model in candidates:
        candidates.remove(_resolved_model)
        candidates.insert(0, _resolved_model)
    candidates = [c for c in candidates if c not in _failed_models]
    candidates = candidates[:MAX_CANDIDATES_PER_CALL]

    last_exc = None
    for name in candidates:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            last_exc = TimeoutError("generate_text timed out")
            _log_failure("generate_text budget", last_exc, model=name, api_key=api_key)
            break
        timeout = min(GENERATE_TIMEOUT_SECONDS, remaining)
        try:
            text = _generate_once(genai, name, content, timeout)
            _resolved_model = name
            return text
        except Exception as exc:
            _log_failure("generate_content", exc, model=name, api_key=api_key)
            last_exc = exc
            if _is_not_found(exc) or _is_transient(exc):
                # Retired model, DeadlineExceeded (504),
                # ServiceUnavailable (503), timeout, or an
                # incompatible non-text model: skip it for the rest
                # of the process and try the next candidate, as
                # long as the total budget leaves a meaningful
                # window. Candidate count stays capped above.
                _failed_models.add(name)
                if _resolved_model == name:
                    _resolved_model = None
                if deadline - time.monotonic() > 2.0:
                    continue
                break
            return friendly_gemini_error(exc)
    if last_exc is not None:
        return friendly_gemini_error(last_exc)
    exc = RuntimeError("no model candidates")
    _log_failure("generate_text", exc, api_key=api_key)
    return friendly_gemini_error(exc)


def safe_generate_text(model_or_content, content=None, genai=None):
    """Backwards-compatible wrapper.

    Old call style: safe_generate_text(model, content) — the passed
    model is ignored in favour of runtime discovery/fallback.
    New call style: safe_generate_text(content).
    """
    if content is None:
        content = model_or_content
    return generate_text(content, genai=genai)
