"""Optional multi-provider architecture.

Gemini is the primary (and only required) provider. If GROQ_API_KEY or
OPENROUTER_API_KEY are present in env/.env or Streamlit Secrets, those
providers become selectable in the UI for text tasks; when absent they
are simply not offered and nothing breaks. Keys are resolved on the
calling (Streamlit script) thread only and never logged.
"""

import os

import requests

from modules.config import generate_text, get_google_api_key

PROVIDERS = {
    "Gemini": {"env": "GOOGLE_API_KEY", "kind": "gemini"},
    "Groq": {
        "env": "GROQ_API_KEY",
        "kind": "openai-compatible",
        "url": "https://api.groq.com/openai/v1/chat/completions",
        "model": "llama-3.3-70b-versatile",
    },
    "OpenRouter": {
        "env": "OPENROUTER_API_KEY",
        "kind": "openai-compatible",
        "url": "https://openrouter.ai/api/v1/chat/completions",
        "model": "meta-llama/llama-3.3-70b-instruct:free",
    },
}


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


def available_providers():
    return [name for name, ok in provider_status().items() if ok] or ["Gemini"]


def _openai_compatible(prompt, cfg, api_key, timeout=45):
    response = requests.post(
        cfg["url"],
        headers={"Authorization": f"Bearer {api_key}"},
        json={
            "model": cfg["model"],
            "messages": [{"role": "user", "content": prompt}],
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"].strip()


def generate(prompt, provider="Gemini"):
    """Generate text via the chosen provider, falling back to Gemini.

    Image/multimodal content (list) always goes to Gemini.
    """
    cfg = PROVIDERS.get(provider, PROVIDERS["Gemini"])
    if cfg["kind"] == "gemini" or not isinstance(prompt, str):
        return generate_text(prompt)
    api_key = get_optional_key(cfg["env"])
    if not api_key:
        return generate_text(prompt)
    try:
        return _openai_compatible(prompt, cfg, api_key)
    except Exception as exc:  # never leak key; class name only
        print(f"[provider] {provider} failed error={type(exc).__name__}", flush=True)
        return generate_text(prompt)
