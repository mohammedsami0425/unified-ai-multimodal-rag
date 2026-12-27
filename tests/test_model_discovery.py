"""Mock tests for runtime Gemini model discovery + fallback. No real key."""
import os
import sys
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["GOOGLE_API_KEY"] = "fake-test-key"

from modules import config


class NotFound(Exception):
    pass


class FakeModel:
    def __init__(self, name, behaviour, calls):
        self.name = name
        self.behaviour = behaviour
        self.calls = calls

    def generate_content(self, content):
        self.calls.append(self.name)
        outcome = self.behaviour.get(self.name, "ok")
        if outcome == "notfound":
            raise NotFound(f"404 models/{self.name} is not found")
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=f" reply from {self.name} ")


class FakeGenAI:
    def __init__(self, listed=None, behaviour=None, list_error=None):
        self.listed = listed or []
        self.behaviour = behaviour or {}
        self.list_error = list_error
        self.calls = []
        self.list_calls = 0
        self.configured_with = None

    def configure(self, api_key=None):
        self.configured_with = api_key

    def list_models(self):
        self.list_calls += 1
        if self.list_error:
            raise self.list_error
        return [
            SimpleNamespace(name=f"models/{name}", supported_generation_methods=methods)
            for name, methods in self.listed
        ]

    def GenerativeModel(self, model_name=None):
        return FakeModel(model_name, self.behaviour, self.calls)


def setup_function():
    config._reset_model_cache()


def test_discovery_filters_and_prefers_newest_flash():
    fake = FakeGenAI(listed=[
        ("gemini-2.0-flash", ["generateContent"]),
        ("gemini-2.5-flash-lite", ["generateContent"]),
        ("gemini-2.5-flash", ["generateContent"]),
        ("gemini-2.5-pro", ["generateContent"]),          # not flash
        ("gemini-embedding-001", ["embedContent"]),       # wrong method
        ("gemini-1.5-flash", ["generateContent"]),
        ("gemini-flash-latest", ["generateContent"]),
    ])
    candidates = config.get_candidate_models(genai=fake)
    assert candidates[:3] == ["gemini-2.5-flash", "gemini-2.5-flash-lite", "gemini-2.0-flash"]
    assert "gemini-2.5-pro" not in candidates
    assert "gemini-embedding-001" not in candidates
    # fallbacks appended, deduped
    assert candidates[-1] == "gemini-1.5-flash" or "gemini-2.0-flash-lite" in candidates
    # cached: second call does not re-list
    config.get_candidate_models(genai=fake)
    assert fake.list_calls == 1


def test_listing_failure_uses_fallback_chain():
    fake = FakeGenAI(list_error=RuntimeError("boom"))
    assert config.get_candidate_models(genai=fake) == config.FALLBACK_MODELS


def test_notfound_falls_through_to_next_candidate_and_caches():
    fake = FakeGenAI(
        list_error=RuntimeError("no listing"),
        behaviour={"gemini-2.5-flash": "notfound", "gemini-2.0-flash": "notfound"},
    )
    assert config.generate_text("hi", genai=fake) == "reply from gemini-2.0-flash-lite"
    assert fake.calls == ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-2.0-flash-lite"]
    # resolved model cached + failed models skipped next time
    fake.calls.clear()
    assert config.generate_text("hi again", genai=fake) == "reply from gemini-2.0-flash-lite"
    assert fake.calls == ["gemini-2.0-flash-lite"]


def test_discovered_model_notfound_then_fallback():
    fake = FakeGenAI(
        listed=[("gemini-9.9-flash", ["generateContent"])],
        behaviour={"gemini-9.9-flash": "notfound"},
    )
    assert config.generate_text("hi", genai=fake) == "reply from gemini-2.5-flash"


def test_all_notfound_gives_friendly_error():
    fake = FakeGenAI(
        list_error=RuntimeError("no listing"),
        behaviour={name: "notfound" for name in config.FALLBACK_MODELS},
    )
    result = config.generate_text("hi", genai=fake)
    assert "currently unavailable" in result
    assert fake.calls == config.FALLBACK_MODELS


def test_quota_error_stops_immediately():
    fake = FakeGenAI(
        list_error=RuntimeError("no listing"),
        behaviour={"gemini-2.5-flash": RuntimeError("429 quota exceeded")},
    )
    result = config.generate_text("hi", genai=fake)
    assert "quota" in result
    assert fake.calls == ["gemini-2.5-flash"]


def test_missing_key():
    old = os.environ.pop("GOOGLE_API_KEY", None)
    try:
        # st.secrets absent locally -> missing key message, no SDK call
        assert config.generate_text("hi", genai=FakeGenAI()) == config.MISSING_KEY_MESSAGE
    finally:
        if old:
            os.environ["GOOGLE_API_KEY"] = old
