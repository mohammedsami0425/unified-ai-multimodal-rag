"""Mock tests for runtime Gemini model discovery + fallback. No real key."""
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["GOOGLE_API_KEY"] = "fake-test-key"

from modules import config


class NotFound(Exception):
    pass


class FakeModel:
    def __init__(self, name, behaviour, calls, request_options_log=None):
        self.name = name
        self.behaviour = behaviour
        self.calls = calls
        self.request_options_log = request_options_log

    def generate_content(self, content, request_options=None):
        self.calls.append(self.name)
        if self.request_options_log is not None:
            self.request_options_log.append(request_options)
        outcome = self.behaviour.get(self.name, "ok")
        if outcome == "hang":
            time.sleep(2)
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
        self.request_options_log = []
        self.list_request_options = None
        self.list_calls = 0
        self.configured_with = None

    def configure(self, api_key=None):
        self.configured_with = api_key

    def list_models(self, request_options=None):
        self.list_calls += 1
        self.list_request_options = request_options
        if self.list_error == "hang":
            time.sleep(2)
        if self.list_error:
            raise self.list_error
        return [
            SimpleNamespace(name=f"models/{name}", supported_generation_methods=methods)
            for name, methods in self.listed
        ]

    def GenerativeModel(self, model_name=None):
        return FakeModel(model_name, self.behaviour, self.calls, self.request_options_log)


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


def test_quota_error_falls_through_to_next_model_bucket():
    # Free-tier quota is PER MODEL (20/day): a 429 on one candidate
    # must try the next model (fresh bucket), not stop the call.
    fake = FakeGenAI(
        list_error=RuntimeError("no listing"),
        behaviour={"gemini-2.5-flash": RuntimeError("429 quota exceeded")},
    )
    result = config.generate_text("hi", genai=fake)
    assert result == "reply from gemini-2.0-flash"
    assert fake.calls == ["gemini-2.5-flash", "gemini-2.0-flash"]
    # quota-exhausted model skipped for the rest of the process
    fake.calls.clear()
    assert config.generate_text("hi again", genai=fake) == "reply from gemini-2.0-flash"
    assert fake.calls == ["gemini-2.0-flash"]


def test_missing_key():
    old = os.environ.pop("GOOGLE_API_KEY", None)
    try:
        # st.secrets absent locally -> missing key message, no SDK call
        assert config.generate_text("hi", genai=FakeGenAI()) == config.MISSING_KEY_MESSAGE
    finally:
        if old:
            os.environ["GOOGLE_API_KEY"] = old


def _patch_timeouts(monkeypatch, discovery=None, generate=None, total=None):
    if discovery is not None:
        monkeypatch.setattr(config, "DISCOVERY_TIMEOUT_SECONDS", discovery)
    if generate is not None:
        monkeypatch.setattr(config, "GENERATE_TIMEOUT_SECONDS", generate)
    if total is not None:
        monkeypatch.setattr(config, "TOTAL_TIMEOUT_SECONDS", total)


def test_discovery_timeout_falls_back_immediately(monkeypatch):
    _patch_timeouts(monkeypatch, discovery=0.2)
    fake = FakeGenAI(list_error="hang")
    start = time.monotonic()
    candidates = config.get_candidate_models(genai=fake)
    elapsed = time.monotonic() - start
    assert candidates == config.FALLBACK_MODELS
    assert elapsed < 1.0  # did not wait for the hung listing
    assert fake.list_request_options == {"timeout": 0.2}


def test_generate_timeout_tries_next_candidate(monkeypatch):
    _patch_timeouts(monkeypatch, generate=0.2, total=5.0)
    fake = FakeGenAI(
        list_error=RuntimeError("no listing"),
        behaviour={"gemini-2.5-flash": "hang"},
    )
    start = time.monotonic()
    result = config.generate_text("hi", genai=fake)
    elapsed = time.monotonic() - start
    assert result == "reply from gemini-2.0-flash"
    assert fake.calls == ["gemini-2.5-flash", "gemini-2.0-flash"]
    assert elapsed < 1.5
    # SDK request timeout passed through, capped per attempt
    assert fake.request_options_log[0] == {"timeout": 0.2}


def test_all_candidates_hang_is_bounded_by_total_timeout(monkeypatch):
    _patch_timeouts(monkeypatch, generate=0.2, total=0.5)
    fake = FakeGenAI(
        list_error=RuntimeError("no listing"),
        behaviour={name: "hang" for name in config.FALLBACK_MODELS},
    )
    start = time.monotonic()
    result = config.generate_text("hi", genai=fake)
    elapsed = time.monotonic() - start
    assert "timed out" in result
    assert elapsed < 1.2  # bounded near the 0.5s total budget
    assert len(fake.calls) <= config.MAX_CANDIDATES_PER_CALL


def test_candidates_capped_per_call(monkeypatch):
    listed = [(f"gemini-2.{i}-flash", ["generateContent"]) for i in range(9, 0, -1)]
    fake = FakeGenAI(
        listed=listed,
        behaviour={name: "notfound" for name, _ in listed},
    )
    result = config.generate_text("hi", genai=fake)
    assert "currently unavailable" in result
    assert len(fake.calls) == config.MAX_CANDIDATES_PER_CALL == 6


def test_generic_error_logs_diagnostics_and_names_class(capsys):
    fake = FakeGenAI(
        list_error=RuntimeError("no listing"),
        behaviour={"gemini-2.5-flash": ValueError("blocked response fake-test-key")},
    )
    result = config.generate_text("hi", genai=fake)
    assert "Something went wrong" in result
    assert "(ValueError)" in result
    err = capsys.readouterr().err
    assert "model discovery failed" in err
    assert "generate_content failed model=gemini-2.5-flash" in err
    assert "error=ValueError" in err
    assert "fake-test-key" not in err  # key redacted from logs


def test_key_resolved_once_on_calling_thread(monkeypatch):
    calls = []
    real = config.get_google_api_key

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(config, "get_google_api_key", counting)
    fake = FakeGenAI(list_error=RuntimeError("no listing"))
    assert config.generate_text("hi", genai=fake).startswith("reply from")
    assert len(calls) == 1
    assert fake.configured_with == "fake-test-key"


class DeadlineExceeded(Exception):
    pass


class ServiceUnavailable(Exception):
    pass


def test_discovery_excludes_non_text_models_exact_live_names():
    # Exact names from live logs: discovery chose gemini-3.8-flash,
    # then gemini-3.8-flash-tts (ValueError inline_data). The TTS
    # model must never be a candidate, nor any other non-text model.
    fake = FakeGenAI(listed=[
        ("gemini-3.8-flash-tts", ["generateContent"]),
        ("gemini-3.8-flash", ["generateContent"]),
        ("gemini-3.8-flash-image", ["generateContent"]),
        ("gemini-3.8-flash-audio", ["generateContent"]),
        ("gemini-3.8-flash-embedding", ["generateContent"]),
        ("gemini-3.8-flash-live", ["generateContent"]),
        ("gemini-3.8-flash-veo", ["generateContent"]),
        ("gemini-3.8-flash-imagen", ["generateContent"]),
        ("gemini-3.8-flash-lyria", ["generateContent"]),
        ("gemini-3.8-flash-transcribe", ["generateContent"]),
        ("gemini-3.8-flash-omni", ["generateContent"]),
        ("gemini-2.5-flash", ["generateContent"]),
    ])
    candidates = config.get_candidate_models(genai=fake)
    assert candidates[0] == "gemini-3.8-flash"
    for fragment in config.NON_TEXT_MODEL_FRAGMENTS:
        assert not any(fragment in c for c in candidates), fragment
    assert "gemini-3.8-flash-tts" not in candidates
    assert "gemini-2.5-flash" in candidates


def test_deadline_exceeded_504_falls_through_to_next_candidate():
    # Live log: gemini-3.8-flash -> DeadlineExceeded 504. Must try
    # the next text candidate, not fail the call (and never TTS).
    fake = FakeGenAI(
        listed=[
            ("gemini-3.8-flash-tts", ["generateContent"]),
            ("gemini-3.8-flash", ["generateContent"]),
            ("gemini-2.5-flash", ["generateContent"]),
        ],
        behaviour={
            "gemini-3.8-flash": DeadlineExceeded("504 Deadline Exceeded"),
            "gemini-3.8-flash-tts": ValueError("inline_data mismatch"),
        },
    )
    assert config.generate_text("hi", genai=fake) == "reply from gemini-2.5-flash"
    assert fake.calls == ["gemini-3.8-flash", "gemini-2.5-flash"]
    # failed model skipped + resolved cached on the next call
    fake.calls.clear()
    assert config.generate_text("hi again", genai=fake) == "reply from gemini-2.5-flash"
    assert fake.calls == ["gemini-2.5-flash"]


def test_service_unavailable_503_falls_through_to_next_candidate():
    fake = FakeGenAI(
        listed=[
            ("gemini-3.8-flash", ["generateContent"]),
            ("gemini-2.5-flash", ["generateContent"]),
        ],
        behaviour={
            "gemini-3.8-flash": ServiceUnavailable("503 Service Unavailable"),
        },
    )
    assert config.generate_text("hi", genai=fake) == "reply from gemini-2.5-flash"
    assert fake.calls == ["gemini-3.8-flash", "gemini-2.5-flash"]


def test_inline_data_valueerror_falls_through_not_generic():
    # Safety net if a non-text model ever reaches generate: the
    # exact live ValueError must fall through, not surface generic.
    fake = FakeGenAI(
        list_error=RuntimeError("no listing"),
        behaviour={
            "gemini-2.5-flash": ValueError(
                "inline_data is not supported for this model"
            ),
        },
    )
    assert config.generate_text("hi", genai=fake) == "reply from gemini-2.0-flash"
    assert fake.calls == ["gemini-2.5-flash", "gemini-2.0-flash"]


def test_all_transient_failures_capped_and_friendly():
    listed = [(f"gemini-3.{i}-flash", ["generateContent"]) for i in range(9, 0, -1)]
    fake = FakeGenAI(
        listed=listed,
        behaviour={name: DeadlineExceeded("504") for name, _ in listed},
    )
    result = config.generate_text("hi", genai=fake)
    assert len(fake.calls) == config.MAX_CANDIDATES_PER_CALL == 6
    assert "timed out" in result or "unavailable" in result
