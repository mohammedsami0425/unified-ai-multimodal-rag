# Image analysis with Gemini Vision Pro
# modules/image_processor.py
from PIL import Image, UnidentifiedImageError
import requests
from io import BytesIO
from google.generativeai import GenerativeModel

def describe_image(image):
    model = GenerativeModel("gemini-1.5-flash")
    response = model.generate_content(["Describe this image in detail", image])
    return response.text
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
