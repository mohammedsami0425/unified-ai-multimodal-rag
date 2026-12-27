"""Shared configuration helpers.

The Gemini API key can come from either:
- a local ``.env`` file / environment variable (local development), or
- Streamlit Community Cloud Secrets (``st.secrets``) when deployed.

Model availability varies by API key/project and Google retires model
names over time, so the model is resolved at runtime: on first use we
list the models the key can actually access (``genai.list_models``)
and cache the choice. Two orderings share that one discovery:
``mode="fast"`` (chat) prefers flash-lite variants first for the
lowest time-to-first-token; ``mode="quality"`` (documents/code/notes)
prefers the newest stable non-lite Flash. TTS/image/audio/live/
embedding/etc. models are always excluded.

Free-tier quota is PER MODEL (e.g. 20 requests/day per model), so a
429 ResourceExhausted on one candidate falls through to the next —
a different model is a different quota bucket. The same fall-through
applies to NotFound / DeadlineExceeded (504) / ServiceUnavailable
(503) / timeouts. Only when every candidate is exhausted (or the key
itself is invalid) does the call stop with a friendly error. The
candidate list deliberately mixes lite, current and older Flash
models for quota diversity.
"""

import inspect
import os
import queue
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


# Static fallback chains, tried in order when model discovery fails or
# a discovered candidate fails (NotFound/504/503/timeout/429 quota).
# Quality: newest non-lite first. Fast (chat): lite first for speed,
# then progressively heavier/older models — each is also a separate
# free-tier quota bucket, so diversity here is quota diversity.
FALLBACK_MODELS = [
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-2.0-flash-lite",
    "gemini-flash-latest",
]
FAST_FALLBACK_MODELS = [
    "gemini-2.5-flash-lite",
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash",
    "gemini-2.0-flash",
    "gemini-flash-latest",
]

# Kept for backwards compatibility / documentation.
GEMINI_MODEL = FALLBACK_MODELS[0]

# Hard bounds so a hung SDK call can never leave the UI spinning
# indefinitely. Discovery gets a short budget and falls back at once on
# timeout/failure; each generate attempt is capped, at most
# MAX_CANDIDATES_PER_CALL models are tried, and the whole call
# (discovery + attempts) is bounded by TOTAL_TIMEOUT_SECONDS.
# Fast/chat mode uses tighter budgets so a slow candidate is abandoned
# quickly in favour of the next one; streaming shows first tokens as
# soon as they arrive either way.
DISCOVERY_TIMEOUT_SECONDS = 8.0
GENERATE_TIMEOUT_SECONDS = 25.0
TOTAL_TIMEOUT_SECONDS = 55.0
FAST_GENERATE_TIMEOUT_SECONDS = 15.0
FAST_TOTAL_TIMEOUT_SECONDS = 40.0
MAX_CANDIDATES_PER_CALL = 6

MISSING_KEY_MESSAGE = (
    "⚠️ Gemini API key missing. Add GOOGLE_API_KEY to your .env file "
    "(local) or Streamlit Secrets (deployed) and restart the app."
)

# Runtime caches (per process). _discovered_models is the raw
# generateContent-capable text-Flash list from one discovery, shared by
# both orderings; _resolved_models[mode] is the first model that
# answered successfully in that mode (also mirrored into Streamlit
# session_state by the app so reruns/new sessions skip rediscovery);
# _failed_models are candidates that failed (NotFound/504/503/timeout/
# 429 quota/incompatible) and are skipped for the rest of the process —
# for quota that is exactly right, the bucket refills tomorrow, not
# this session. _discovery_lock makes warm-up + first call share one
# listing instead of racing two.
_discovered_models = None
_resolved_models = {}
_failed_models = set()
_discovery_lock = threading.Lock()
_warmup_started = False


def _reset_model_cache():
    """Clear runtime model caches (used by tests)."""
    global _discovered_models, _warmup_started
    _discovered_models = None
    _resolved_models.clear()
    _failed_models.clear()
    _warmup_started = False


def get_resolved_model(mode="quality"):
    """Model that last answered in ``mode`` (or None)."""
    return _resolved_models.get(mode)


def set_resolved_model(mode, model):
    """Restore a resolved model (e.g. from st.session_state).

    Lets a fresh session/rerun go straight to a known-good model
    without waiting on discovery; discovery still runs (warm-up) to
    populate fallbacks behind it.
    """
    if model:
        _resolved_models[mode] = model
        _failed_models.discard(model)


def _is_not_found(exc):
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return "notfound" in name or "404" in text or "not found" in text


def _is_quota(exc):
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return (
        "resourceexhausted" in name
        or "429" in text
        or "quota" in text
        or "rate limit" in text
    )


def _is_transient(exc):
    """Errors worth retrying on the next candidate model.

    DeadlineExceeded (504), ServiceUnavailable (503) and quota
    ResourceExhausted (429) are per-model conditions: free-tier quota
    is per model (e.g. 20 requests/day), so the next candidate is a
    fresh quota bucket and may answer fine. They fall through exactly
    like NotFound; the call only stops when every candidate is
    exhausted. Invalid-key errors are NOT transient — they would fail
    identically on every candidate.
    """
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return (
        _is_quota(exc)
        or _is_timeout(exc)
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


def _flash_sort_key_fast(name):
    """Sort key for chat: flash-lite first (fastest), newest lite first.

    Lite models have the lowest time-to-first-token and their own
    quota buckets; non-lite current/older models follow as fallbacks,
    the "latest" alias last (it tracks the heavy model).
    """
    lowered = name.lower()
    match = re.search(r"gemini-(\d+)(?:\.(\d+))?", lowered)
    version = (int(match.group(1)), int(match.group(2) or 0)) if match else (0, 0)
    is_preview = 1 if ("preview" in lowered or "exp" in lowered) else 0
    if "latest" in lowered:
        bucket = 3
    elif "lite" in lowered:
        bucket = 0
    elif version >= (2, 0):
        bucket = 1
    else:
        bucket = 2
    return (bucket, -version[0], -version[1], is_preview, lowered)


def _order_candidates(models, mode):
    """Order discovered models for ``mode`` + append fallback chain."""
    key = _flash_sort_key_fast if mode == "fast" else _flash_sort_key
    ordered = sorted(models, key=key)
    fallbacks = FAST_FALLBACK_MODELS if mode == "fast" else FALLBACK_MODELS
    for fallback in fallbacks:
        if fallback not in ordered:
            ordered.append(fallback)
    return ordered


def _list_models(genai, timeout):
    """List models, passing the SDK request timeout if supported."""
    if _accepts_request_options(genai.list_models):
        return list(genai.list_models(request_options={"timeout": timeout}))
    return list(genai.list_models())


def _discover_models(genai, timeout=DISCOVERY_TIMEOUT_SECONDS):
    """Return generateContent-capable Gemini Flash text model names.

    Raw (unordered) list; ordering is per-mode in _order_candidates.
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
    return discovered


def _ensure_discovery(genai=None, deadline=None, api_key=None):
    """Run discovery once per process (thread-safe) and cache raw list.

    Returns the discovered list ([] if listing failed/timed out — the
    static fallback chains then carry the call, and discovery is not
    retried this process so a broken listing never taxes every call).
    """
    global _discovered_models
    if _discovered_models is not None:
        return _discovered_models
    with _discovery_lock:
        if _discovered_models is not None:
            return _discovered_models
        timeout = DISCOVERY_TIMEOUT_SECONDS
        if deadline is not None:
            timeout = min(timeout, deadline - time.monotonic())
        try:
            if timeout <= 0:
                raise TimeoutError("model discovery skipped: no time budget left")
            if genai is None:
                import google.generativeai as genai
            # Key is resolved by the caller on the main (Streamlit
            # script) thread and passed in explicitly; never read
            # st.secrets from a worker/warm-up thread.
            if api_key is None:
                api_key = get_google_api_key()
            genai.configure(api_key=api_key)
            _discovered_models = _discover_models(genai, timeout=timeout)
        except Exception as exc:
            _log_failure("model discovery", exc, api_key=api_key)
            _discovered_models = []
        return _discovered_models


def get_candidate_models(genai=None, deadline=None, api_key=None, mode="quality"):
    """Ordered candidates for ``mode``: discovered first, then fallbacks.

    mode="fast" (chat) puts flash-lite first; mode="quality" puts the
    newest non-lite first. Both include lite + older models behind the
    head for per-model quota diversity. Discovery itself runs once.
    """
    discovered = _ensure_discovery(genai=genai, deadline=deadline, api_key=api_key)
    return _order_candidates(discovered, mode)


def warm_up_discovery(api_key=None):
    """Kick off model discovery in a background thread (app load).

    The first user message then skips the listing latency entirely.
    ``api_key`` must be resolved by the caller on the main thread —
    the warm-up thread never touches st.secrets. Returns True if a
    warm-up thread was started, False if already done/started/no key.
    """
    global _warmup_started
    if _discovered_models is not None or _warmup_started or not api_key:
        return False
    _warmup_started = True

    def runner():
        try:
            _ensure_discovery(api_key=api_key)
        except Exception:
            pass  # _ensure_discovery already logged; fallbacks apply

    threading.Thread(target=runner, daemon=True, name="gemini-warmup").start()
    return True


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


def _mode_budgets(mode):
    if mode == "fast":
        return FAST_GENERATE_TIMEOUT_SECONDS, FAST_TOTAL_TIMEOUT_SECONDS
    return GENERATE_TIMEOUT_SECONDS, TOTAL_TIMEOUT_SECONDS


def _prepare(genai, mode):
    """Resolve key/configure/candidates for a call.

    Returns (api_key, candidates, deadline) or (None, friendly, None).
    Key is resolved exactly once, here on the calling (Streamlit
    script) thread, and passed explicitly onwards; worker threads
    spawned for timeouts/streaming must never touch st.secrets.
    """
    api_key = get_google_api_key()
    if not api_key:
        return None, MISSING_KEY_MESSAGE, None
    try:
        genai.configure(api_key=api_key)
    except Exception as exc:
        _log_failure("configure", exc, api_key=api_key)
        return None, friendly_gemini_error(exc), None

    _, total = _mode_budgets(mode)
    deadline = time.monotonic() + total
    resolved = _resolved_models.get(mode)
    if resolved and _discovered_models is None and _discovery_lock.locked():
        # Warm-up listing still in flight but we already know a model
        # that answers (restored from session): don't block on it.
        candidates = _order_candidates([], mode)
    else:
        candidates = get_candidate_models(
            genai=genai, deadline=deadline, api_key=api_key, mode=mode
        )
    if resolved:
        if resolved in candidates:
            candidates.remove(resolved)
        candidates.insert(0, resolved)
    candidates = [c for c in candidates if c not in _failed_models]
    return api_key, candidates[:MAX_CANDIDATES_PER_CALL], deadline


def _mark_failed(mode, name):
    _failed_models.add(name)
    if _resolved_models.get(mode) == name:
        _resolved_models.pop(mode, None)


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


def generate_text(content, genai=None, mode="quality"):
    """Generate text, discovering/falling back across models as needed.

    mode="fast" (chat) tries flash-lite first with tighter budgets;
    mode="quality" (doc/code/notes) tries the newest non-lite first.
    On NotFound, quota ResourceExhausted (429 — per-model bucket, so
    the next candidate may have quota), DeadlineExceeded (504),
    ServiceUnavailable (503), a timeout, or an incompatible-model
    error, the next candidate is tried automatically, up to
    MAX_CANDIDATES_PER_CALL attempts. Only invalid-key/generic errors
    stop immediately; quota stops the call only once every candidate
    is exhausted. The first model that answers is cached per mode
    and tried first on subsequent calls.
    """
    if genai is None:
        import google.generativeai as genai
    api_key, candidates, deadline = _prepare(genai, mode)
    if api_key is None:
        return candidates  # friendly message / missing key
    per_attempt, _ = _mode_budgets(mode)

    last_exc = None
    for name in candidates:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            last_exc = TimeoutError("generate_text timed out")
            _log_failure("generate_text budget", last_exc, model=name, api_key=api_key)
            break
        timeout = min(per_attempt, remaining)
        try:
            text = _generate_once(genai, name, content, timeout)
            _resolved_models[mode] = name
            return text
        except Exception as exc:
            _log_failure("generate_content", exc, model=name, api_key=api_key)
            last_exc = exc
            if _is_not_found(exc) or _is_transient(exc):
                # Retired model, per-model quota bucket exhausted,
                # 504/503, timeout, or incompatible non-text model:
                # skip it for the rest of the process and try the
                # next candidate while budget remains.
                _mark_failed(mode, name)
                if deadline - time.monotonic() > 2.0:
                    continue
                break
            return friendly_gemini_error(exc)
    if last_exc is not None:
        return friendly_gemini_error(last_exc)
    if not candidates:
        # Every candidate already failed earlier this process (e.g.
        # all per-model quota buckets exhausted).
        return (
            "⚠️ All AI models are currently unavailable — free-tier "
            "quota may be exhausted for today. Please try again later."
        )
    exc = RuntimeError("no model candidates")
    _log_failure("generate_text", exc, api_key=api_key)
    return friendly_gemini_error(exc)


def _accepts_stream(func):
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    if "stream" in params:
        return True
    return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _stream_once(genai, name, content, timeout):
    """Yield text chunks from one candidate; raise on failure.

    The SDK iterator runs in a daemon producer thread feeding a queue,
    so a hung stream is bounded by ``timeout`` (time to first chunk
    and between chunks) instead of blocking the UI. If the SDK/mock
    has no stream support, falls back to one non-stream call yielded
    as a single chunk.
    """
    model = genai.GenerativeModel(model_name=name)
    if not _accepts_stream(model.generate_content):
        yield _generate_once(genai, name, content, timeout)
        return

    chunks_q = queue.Queue()

    def producer():
        try:
            kwargs = {"stream": True}
            if _accepts_request_options(model.generate_content):
                kwargs["request_options"] = {"timeout": timeout}
            for chunk in model.generate_content(content, **kwargs):
                text = getattr(chunk, "text", "") or ""
                if text:
                    chunks_q.put(("chunk", text))
            chunks_q.put(("done", None))
        except BaseException as exc:  # surfaced to caller below
            chunks_q.put(("error", exc))

    threading.Thread(target=producer, daemon=True).start()
    while True:
        try:
            kind, payload = chunks_q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError(f"stream ({name}) timed out after {timeout:.0f}s")
        if kind == "chunk":
            yield payload
        elif kind == "error":
            raise payload
        else:
            return


def generate_text_stream(content, genai=None, mode="fast"):
    """Streaming variant of generate_text: yields reply chunks live.

    Same candidate order, quota/transient fall-through and budgets.
    Fall-through happens only if a candidate fails BEFORE yielding
    any chunk; once text is on screen a mid-stream failure ends the
    reply with a friendly note instead of restarting on another
    model (which would duplicate text). Always yields at least one
    string (the friendly error if every candidate fails).
    """
    if genai is None:
        import google.generativeai as genai
    api_key, candidates, deadline = _prepare(genai, mode)
    if api_key is None:
        yield candidates
        return
    per_attempt, _ = _mode_budgets(mode)

    last_exc = None
    for name in candidates:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            last_exc = TimeoutError("generate_text_stream timed out")
            _log_failure("generate_text budget", last_exc, model=name, api_key=api_key)
            break
        timeout = min(per_attempt, remaining)
        yielded = False
        try:
            for chunk in _stream_once(genai, name, content, timeout):
                yielded = True
                yield chunk
            _resolved_models[mode] = name
            return
        except Exception as exc:
            _log_failure("generate_content stream", exc, model=name, api_key=api_key)
            last_exc = exc
            if yielded:
                yield "\n\n" + friendly_gemini_error(exc)
                return
            if _is_not_found(exc) or _is_transient(exc):
                _mark_failed(mode, name)
                if deadline - time.monotonic() > 2.0:
                    continue
                break
            yield friendly_gemini_error(exc)
            return
    if last_exc is not None:
        yield friendly_gemini_error(last_exc)
    elif not candidates:
        yield (
            "⚠️ All AI models are currently unavailable — free-tier "
            "quota may be exhausted for today. Please try again later."
        )
    else:
        yield friendly_gemini_error(RuntimeError("no model candidates"))


def safe_generate_text(model_or_content, content=None, genai=None, mode="quality"):
    """Backwards-compatible wrapper.

    Old call style: safe_generate_text(model, content) — the passed
    model is ignored in favour of runtime discovery/fallback.
    New call style: safe_generate_text(content).
    """
    if content is None:
        content = model_or_content
    return generate_text(content, genai=genai, mode=mode)
