"""Image loading + analysis (Gemini vision via tools.image_task)."""

from io import BytesIO

import requests
from PIL import Image, UnidentifiedImageError

from modules import tools


def describe_image(image, task="Describe", extra=""):
    return tools.image_task(image, task, extra)


def load_image_from_url(url):
    try:
        response = requests.get(url, timeout=20)
        response.raise_for_status()
        image = Image.open(BytesIO(response.content))
        image.verify()
        return Image.open(BytesIO(response.content))
    except (UnidentifiedImageError, Exception) as exc:
        print(f"Image loading failed: {type(exc).__name__}")
        return None
