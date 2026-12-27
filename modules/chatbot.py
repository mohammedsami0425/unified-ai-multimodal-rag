"""Backwards-compatible wrappers around the specialist tools."""

from modules import tools
from modules.config import MISSING_KEY_MESSAGE, generate_text, get_google_api_key


def get_gemini_reply(prompt):
    if not get_google_api_key():
        return MISSING_KEY_MESSAGE
    return generate_text(prompt, mode="fast")


def get_gemini_rag_reply(context, question):
    if not get_google_api_key():
        return MISSING_KEY_MESSAGE
    return tools.document_qa([("Chunk 1 · context", context)], question)


def translate_text(text, target_language):
    return tools.translate(text, target_language)
