from modules.config import MISSING_KEY_MESSAGE, generate_text, get_google_api_key


def get_gemini_reply(prompt):
    if not get_google_api_key():
        return MISSING_KEY_MESSAGE
    return generate_text(prompt)


def get_gemini_rag_reply(context, question):
    if not get_google_api_key():
        return MISSING_KEY_MESSAGE
    prompt = f"You are a helpful assistant. Given the following document or data:\n\n{context}\n\nAnswer the question: {question}"
    return generate_text(prompt)


def translate_text(text, target_language):
    prompt = f"Translate the following into {target_language}:\n\n{text}"
    return get_gemini_reply(prompt)
