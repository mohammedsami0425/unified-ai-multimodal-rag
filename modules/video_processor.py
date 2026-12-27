import os
import cv2
import tempfile
from pytube import YouTube
from youtube_transcript_api import YouTubeTranscriptApi
from google.generativeai import GenerativeModel
import google.generativeai as genai
from youtube_transcript_api import YouTubeTranscriptApi, TranscriptsDisabled, NoTranscriptFound
from youtube_transcript_api.formatters import TextFormatter


from PIL import Image
from typing import List

# Configure Gemini API
from modules.config import GEMINI_MODEL, MISSING_KEY_MESSAGE, get_google_api_key, safe_generate_text

genai.configure(api_key=get_google_api_key())
model = GenerativeModel(GEMINI_MODEL)

def extract_youtube_video_id(url: str) -> str:
    if "watch?v=" in url:
        return url.split("watch?v=")[-1].split("&")[0]
    elif "youtu.be/" in url:
        return url.split("youtu.be/")[-1].split("?")[0]
    return None
def get_youtube_transcript(youtube_url):
    try:
        video_id = youtube_url.split("v=")[-1].split("&")[0]
        # First try English
        try:
            transcript = YouTubeTranscriptApi.get_transcript(video_id, languages=['en'])
        except:
            # Fallback to first available language
            available_transcripts = YouTubeTranscriptApi.list_transcripts(video_id)
            transcript = available_transcripts.find_transcript(['en-US', 'en', 'hi', 'ko', 'es']).fetch()
        formatter = TextFormatter()
        return formatter.format_transcript(transcript)
    
    except TranscriptsDisabled:
        return "⚠️ Transcripts are disabled for this video."
    except NoTranscriptFound:
        return "⚠️ No transcript found in supported languages."
    except Exception as e:
        return f"❌ Error getting transcript: {e}"


def summarize_transcript_with_gemini(transcript: str) -> str:
    if not transcript:
        return "Transcript is empty or unavailable."
    
    if not get_google_api_key():
        return MISSING_KEY_MESSAGE
    prompt = f"Summarize the following YouTube transcript for educational purposes:\n\n{transcript}"
    return safe_generate_text(model, prompt)

def extract_frames_from_video(file, frame_rate=1) -> List[Image.Image]:
    frames = []
    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp_file:
        tmp_file.write(file.read())
        tmp_path = tmp_file.name

    cap = cv2.VideoCapture(tmp_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = int(fps * frame_rate)
    frame_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_count % frame_interval == 0:
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            image = Image.fromarray(rgb_frame)
            frames.append(image)
        frame_count += 1

    cap.release()
    os.remove(tmp_path)
    return frames
