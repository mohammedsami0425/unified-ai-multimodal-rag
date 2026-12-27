"""Tests for specialist tools, chunking, providers. No real keys."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ.pop("GROQ_API_KEY", None)
os.environ.pop("OPENROUTER_API_KEY", None)

from modules import doc_processor, providers, tools, video_processor


def _capture(monkeypatch):
    seen = {}

    def fake_generate(prompt, provider="Gemini", mode="quality"):
        seen["prompt"] = prompt
        seen["provider"] = provider
        seen["mode"] = mode
        return "ok"

    monkeypatch.setattr(tools, "generate", fake_generate)
    return seen


def test_smart_chat_includes_history(monkeypatch):
    seen = _capture(monkeypatch)
    history = [{"role": "user", "content": "my name is Sam"}]
    assert tools.smart_chat(history, "what is my name?") == "ok"
    assert "my name is Sam" in seen["prompt"]


def test_document_qa_cites_chunks(monkeypatch):
    seen = _capture(monkeypatch)
    tools.document_qa([("Chunk 1 · a.pdf", "revenue grew")], "revenue?")
    assert "[Chunk 1 · a.pdf]" in seen["prompt"]
    assert "Cite" in seen["prompt"]


def test_each_tool_builds_specialist_prompt(monkeypatch):
    seen = _capture(monkeypatch)
    tools.notes_forge("supply chain", "Flashcards")
    assert "flashcards" in seen["prompt"]
    tools.code_helper("sort a list", language="Python")
    assert "expert Python" in seen["prompt"]
    tools.interview_prep("SCM Specialist", "tell me about yourself", "Mock Q&A")
    assert "STAR" in seen["prompt"]
    tools.polisher("hi sir i want job", "Email", "Professional")
    assert "invent nothing" in seen["prompt"]
    tools.translate("hello", "Telugu")
    assert "Telugu" in seen["prompt"]
    tools.youtube_summary("transcript text")
    assert "TL;DR" in seen["prompt"]


def test_image_task_uses_gemini_vision(monkeypatch):
    seen = _capture(monkeypatch)
    tools.image_task(object(), "OCR — extract text", provider="Groq")
    assert seen["provider"] == "Gemini"
    assert "Extract ALL text" in seen["prompt"][0]


def test_chunking_and_retrieval():
    text = ("apple banana " * 400) + ("zebra quantum " * 400)
    chunks = doc_processor.chunk_text(text, source="x.txt")
    assert len(chunks) > 2
    assert chunks[0][0].startswith("Chunk 1")
    best = doc_processor.relevant_chunks(chunks, "zebra quantum", top_k=2)
    assert any("zebra" in c[1] for c in best)


def test_optional_providers_absent_gracefully(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    status = providers.provider_status()
    assert status["Groq"] is False
    assert status["OpenRouter"] is False
    assert "Gemini" in providers.available_providers()


def test_youtube_id_extraction():
    assert video_processor.extract_youtube_video_id(
        "https://www.youtube.com/watch?v=abc123XYZ_-&t=5") == "abc123XYZ_-"
    assert video_processor.extract_youtube_video_id(
        "https://youtu.be/abc123XYZ_-") == "abc123XYZ_-"
    assert video_processor.extract_youtube_video_id("not a url") is None
