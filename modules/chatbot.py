import google.generativeai as genai

from modules.config import GEMINI_MODEL, MISSING_KEY_MESSAGE, get_google_api_key, safe_generate_text

api_key = get_google_api_key()

genai.configure(api_key=api_key)
model = genai.GenerativeModel(model_name=GEMINI_MODEL)

def get_gemini_reply(prompt):
    if not api_key:
        return MISSING_KEY_MESSAGE
    return safe_generate_text(model, prompt)

def get_gemini_rag_reply(context, question):
    if not api_key:
        return MISSING_KEY_MESSAGE
    prompt = f"You are a helpful assistant. Given the following document or data:\n\n{context}\n\nAnswer the question: {question}"
    return safe_generate_text(model, prompt)

def translate_text(text, target_language):
    prompt = f"Translate the following into {target_language}:\n\n{text}"
    return get_gemini_reply(prompt)
