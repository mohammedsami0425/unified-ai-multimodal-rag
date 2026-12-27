# Image analysis with Gemini Vision Pro
# modules/image_processor.py
from PIL import Image, UnidentifiedImageError
import requests
from io import BytesIO
from google.generativeai import GenerativeModel

from modules.config import GEMINI_MODEL, MISSING_KEY_MESSAGE, get_google_api_key, safe_generate_text

def describe_image(image):
    if not get_google_api_key():
        return MISSING_KEY_MESSAGE
    model = GenerativeModel(GEMINI_MODEL)
    return safe_generate_text(model, ["Describe this image in detail", image])
def load_image_from_url(url):
    try:
        response = requests.get(url)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content))
        image.verify()  # Validate image
        image = Image.open(BytesIO(response.content))  # Reopen after verify
        return image
    except UnidentifiedImageError:
        print("Error: Cannot identify image from the URL provided.")
        return None
    except Exception as e:
        print(f"Image loading failed: {e}")
        return None
