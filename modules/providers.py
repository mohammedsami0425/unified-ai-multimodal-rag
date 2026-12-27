"""Multi-provider routing, speed-first.

Groq is the fastest engine (very low time-to-first-token, generous
free tier): if GROQ_API_KEY is present it becomes the DEFAULT engine
for text tasks, streaming token-by-token over plain ``requests`` SSE
(no extra SDK). Chat uses a small fast model (llama-3.1-8b-instant),
quality modes (doc/code/notes) use llama-3.3-70b-versatile; both are
configurable via GROQ_FAST_MODEL / GROQ_MODEL secrets or env.

Gemini remains the vision engine and the fallback: if Groq/OpenRouter
fail before producing text, the call falls through to Gemini (whose
own per-model quota fall-through then applies). OpenRouter stays an
optional selectable engine. Keys are resolved on the calling
(Streamlit script) thread only and never logged.
"""

import json
import os

import requests

from modules.config import generate_text, generate_text_stream, get_google_api_key

PROVIDERS = {
    "Gemini": {"env": "GOOGLE_API_KEY", "kind": "gemini"},
    "Groq": {
        "env": "GROQ_API_KEY",
        "kind": "openai-compatible",
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "llama-3.3-70b-versatile",
        "fast_model": "llama-3.1-8b-instant",
        "model_env": "GROQ_MODEL",
        "fast_model_env": "GROQ_FAST_MODEL",
    },
    "OpenRouter": {
        "env": "OPENROUTER_API_KEY",
        "kind": "openai-compatible",
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
        "fast_model": "meta-llama/llama-3.3-70b-instruct:free",
        "model_env": "OPENROUTER_MODEL",
        "fast_model_env": "OPENROUTER_FAST_MODEL",
    },
}

# (connect, read) — fail fast to the Gemini fallback instead of hanging.
HTTP_TIMEOUT = (5, 30)


def get_optional_key(env_name):
    """Env/.env first, then Streamlit Secrets (main thread only)."""
    key = os.getenv(env_name)
    if key:
        return key
    try:
        import streamlit as st

        return st.secrets.get(env_name)
    except Exception:
        return None


def provider_status():
    """{provider_name: bool available} — Gemini via its own resolver."""
    status = {}
    for name, cfg in PROVIDERS.items():
        if cfg["kind"] == "gemini":
            status[name] = bool(get_google_api_key())
        else:
            status[name] = bool(get_optional_key(cfg["env"]))
    return status


def default_provider():
    """Fastest available engine: Groq when keyed, else Gemini."""
    if get_optional_key(PROVIDERS["Groq"]["env"]):
        return "Groq"
    return "Gemini"


def available_providers():
    """Selectable engines, default (fastest) first."""
    status = provider_status()
    ordered = [default_provider()] + [
        name for name in ("Groq", "Gemini", "OpenRouter") if name != default_provider()
    ]
    available = [name for name in ordered if status.get(name)]
    return available or ["Gemini"]


def _model_for(cfg, mode):
    if mode == "fast":
        return get_optional_key(cfg["fast_model_env"]) or cfg["fast_model"]
    return get_optional_key(cfg["model_env"]) or cfg["model"]


def _payload(prompt, cfg, mode, stream):
    return {
        "model": _model_for(cfg, mode),
        "messages": [{"role": "user", "content": prompt}],
        "stream": stream,
    }


def _openai_compatible(prompt, cfg, api_key, mode="quality"):
    response = requests.post(
        cfg["url"],
        headers={"Authorization": f"Bearer {api_key}"},
        json=_payload(prompt, cfg, mode, stream=False),
        timeout=HTTP_TIMEOUT,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def _openai_compatible_stream(prompt, cfg, api_key, mode="fast"):
    """Yield content deltas from an OpenAI-style SSE stream."""
    response = requests.post(
        cfg["url"],
        headers={"Authorization": f"Bearer {api_key}"},
        json=_payload(prompt, cfg, mode, stream=True),
        timeout=HTTP_TIMEOUT,
        stream=True,
    )
    response.raise_for_status()
    for line in response.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            delta = json.loads(data)["choices"][0]["delta"].get("content")
        except (ValueError, KeyError, IndexError, TypeError):
            continue
        if delta:
            yield delta


def generate(prompt, provider=None, mode="quality"):
    """Generate text via the chosen provider, falling back to Gemini.

    provider=None means the fastest available engine. mode="fast"
    (chat) vs "quality" (doc/code/notes) selects model tier on every
    provider. Image/multimodal content (list) always goes to Gemini.
    """
    provider = provider or default_provider()
    cfg = PROVIDERS.get(provider, PROVIDERS["Gemini"])
    if cfg["kind"] == "gemini" or not isinstance(prompt, str):
        return generate_text(prompt, mode=mode)
    api_key = get_optional_key(cfg["env"])
    if not api_key:
        return generate_text(prompt, mode=mode)
    try:
        return _openai_compatible(prompt, cfg, api_key, mode=mode)
    except Exception as exc:  # never leak key; class name only
        print(f"[provider] {provider} failed error={type(exc).__name__}", flush=True)
        return generate_text(prompt, mode=mode)


def generate_stream(prompt, provider=None, mode="fast"):
    """Streaming variant: yields chunks as they arrive.

    Falls through to Gemini streaming if the chosen provider fails
    before yielding anything; a mid-stream failure ends with a note
    rather than restarting (which would duplicate text on screen).
    """
    provider = provider or default_provider()
    cfg = PROVIDERS.get(provider, PROVIDERS["Gemini"])
    if cfg["kind"] == "gemini" or not isinstance(prompt, str):
        yield from generate_text_stream(prompt, mode=mode)
        return
    api_key = get_optional_key(cfg["env"])
    if not api_key:
        yield from generate_text_stream(prompt, mode=mode)
        return
    yielded = False
    try:
        for chunk in _openai_compatible_stream(prompt, cfg, api_key, mode=mode):
            yielded = True
            yield chunk
        if not yielded:
            raise RuntimeError("empty stream")
    except Exception as exc:  # never leak key; class name only
        print(f"[provider] {provider} stream failed error={type(exc).__name__}", flush=True)
        if yielded:
            yield "\n\n⚠️ The AI service interrupted the reply. Please try again."
        else:
            yield from generate_text_stream(prompt, mode=mode)
