"""YouTube transcript extraction for YouTube Brain (no pytube/opencv)."""

import re


def extract_youtube_video_id(url):
    if not url:
        return None
    match = re.search(
        r"(?:youtube\.com/watch\?[^#]*v=|youtu\.be/|youtube\.com/shorts/|youtube\.com/embed/)([A-Za-z0-9_-]{6,})",
        url,
    )
    return match.group(1) if match else None


def get_youtube_transcript(youtube_url):
    video_id = extract_youtube_video_id(youtube_url)
    if not video_id:
        return "❌ Could not find a video ID in that URL."
    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        try:
            fetched = YouTubeTranscriptApi().fetch(
                video_id, languages=["en", "en-US", "hi"]
            )
            return " ".join(snippet.text for snippet in fetched)
        except AttributeError:
            parts = YouTubeTranscriptApi.get_transcript(
                video_id, languages=["en", "en-US", "hi"]
            )
            return " ".join(part["text"] for part in parts)
    except Exception as exc:
        return f"❌ Transcript unavailable ({type(exc).__name__}). The video may have captions disabled."


def summarize_transcript_with_gemini(transcript, provider="Gemini"):
    from modules.tools import youtube_summary

    if not transcript:
        return "Transcript is empty or unavailable."
    return youtube_summary(transcript, provider)
