"""Shared configuration helpers.

The Gemini API key can come from either:
- a local ``.env`` file / environment variable (local development), or
- Streamlit Community Cloud Secrets (``st.secrets``) when deployed.
"""

import os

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


# Current stable Gemini model. The old gemini-1.5-flash name has been
# retired by Google and now returns NotFound on generate_content.
GEMINI_MODEL = "gemini-2.5-flash"

MISSING_KEY_MESSAGE = (
    "⚠️ Gemini API key missing. Add GOOGLE_API_KEY to your .env file "
    "(local) or Streamlit Secrets (deployed) and restart the app."
)


def friendly_gemini_error(exc):
    """Map a Gemini SDK exception to a user-friendly message.

    Never surfaces the raw exception/traceback in the UI.
    """
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    if "notfound" in name or "404" in text or "not found" in text:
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


def safe_generate_text(model, content):
    """Call model.generate_content, returning friendly text on any error."""
    try:
        response = model.generate_content(content)
        return response.text.strip()
    except Exception as exc:  # SDK errors, blocked responses, network, etc.
        return friendly_gemini_error(exc)
