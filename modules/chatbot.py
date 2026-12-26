import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

genai.configure(api_key=api_key)
model = genai.GenerativeModel(model_name="gemini-1.5-flash")

def get_gemini_reply(prompt):
    response = model.generate_content(prompt)
    return response.text.strip()

def get_gemini_rag_reply(context, question):
    prompt = f"You are a helpful assistant. Given the following document or data:\n\n{context}\n\nAnswer the question: {question}"
    response = model.generate_content(prompt)
    return response.text.strip()

def translate_text(text, target_language):
    prompt = f"Translate the following into {target_language}:\n\n{text}"
    return get_gemini_reply(prompt)
