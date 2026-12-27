import google.generativeai as genai

from modules.config import get_google_api_key

api_key = get_google_api_key()

genai.configure(api_key=api_key)
model = genai.GenerativeModel(model_name="gemini-1.5-flash")

def get_gemini_reply(prompt):
    if not api_key:
        return "⚠️ Gemini API key missing. Add GOOGLE_API_KEY to your .env file (local) or Streamlit Secrets (deployed) and restart the app."
    response = model.generate_content(prompt)
    return response.text.strip()

def get_gemini_rag_reply(context, question):
    if not api_key:
        return "⚠️ Gemini API key missing. Add GOOGLE_API_KEY to your .env file (local) or Streamlit Secrets (deployed) and restart the app."
    prompt = f"You are a helpful assistant. Given the following document or data:\n\n{context}\n\nAnswer the question: {question}"
    response = model.generate_content(prompt)
    return response.text.strip()

def translate_text(text, target_language):
    prompt = f"Translate the following into {target_language}:\n\n{text}"
    return get_gemini_reply(prompt)
