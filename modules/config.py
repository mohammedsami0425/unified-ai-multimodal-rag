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
