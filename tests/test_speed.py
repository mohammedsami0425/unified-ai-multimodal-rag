"""Speed tests: lite-first routing, streaming, warm-up, Groq. Mock only."""
import json
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
os.environ["GOOGLE_API_KEY"] = "fake-test-key"

from modules import config, providers, tools
from test_model_discovery import FakeGenAI


class ResourceExhausted(Exception):
    pass


def setup_function():
    config._reset_model_cache()


LISTED = [
    ("gemini-3.8-flash", ["generateContent"]),
    ("gemini-3.8-flash-lite", ["generateContent"]),
    ("gemini-2.5-flash", ["generateContent"]),
    ("gemini-2.5-flash-lite", ["generateContent"]),
    ("gemini-2.0-flash", ["generateContent"]),
    ("gemini-3.8-flash-tts", ["generateContent"]),
]


def test_fast_mode_prefers_lite_quality_prefers_non_lite():
    fake = FakeGenAI(listed=LISTED)
    fast = config.get_candidate_models(genai=fake, mode="fast")
    quality = config.get_candidate_models(genai=fake, mode="quality")
    assert fast[0] == "gemini-3.8-flash-lite"
    assert fast[1] == "gemini-2.5-flash-lite"
    assert quality[0] == "gemini-3.8-flash"
    # quota diversity: lite + older models present in both orderings
    for candidates in (fast, quality):
        assert "gemini-2.0-flash" in candidates
        assert any("lite" in c for c in candidates)
        assert not any("tts" in c for c in candidates)
    assert fake.list_calls == 1  # one discovery shared by both modes


def test_quota_exhaustion_walks_all_buckets_then_friendly():
    # Live finding: 429 on gemini-3.7/3.8-flash, retry hours later.
    # Every candidate gets tried (each a separate quota bucket);
    # only total exhaustion surfaces the quota message.
    fake = FakeGenAI(
        listed=LISTED,
        behaviour={name: ResourceExhausted("429 quota")
                   for name, _ in LISTED + [("gemini-2.0-flash-lite", [])]},
    )
    result = config.generate_text("hi", genai=fake, mode="fast")
    assert "quota" in result
    assert fake.calls[0] == "gemini-3.8-flash-lite"  # lite bucket first
    assert len(fake.calls) == config.MAX_CANDIDATES_PER_CALL
    assert len(set(fake.calls)) == len(fake.calls)  # distinct buckets


def test_quota_on_newest_falls_to_lite_bucket():
    fake = FakeGenAI(
        listed=LISTED,
        behaviour={"gemini-3.8-flash": ResourceExhausted("429 quota")},
    )
    # next bucket in quality order is the same-version lite model
    assert config.generate_text("hi", genai=fake, mode="quality") == (
        "reply from gemini-3.8-flash-lite"
    )


class StreamingFakeGenAI(FakeGenAI):
    def GenerativeModel(self, model_name=None):
        behaviour, calls = self.behaviour, self.calls

        class Model:
            def generate_content(self, content, stream=False, request_options=None):
                calls.append(model_name)
                outcome = behaviour.get(model_name, "ok")
                if isinstance(outcome, Exception):
                    raise outcome
                if stream:
                    return iter(
                        SimpleNamespace(text=part)
                        for part in ["Hello ", "Sam", "!"]
                    )
                return SimpleNamespace(text="Hello Sam!")

        return Model()


def test_streaming_yields_chunks_and_caches_resolved():
    fake = StreamingFakeGenAI(listed=LISTED)
    chunks = list(config.generate_text_stream("hi", genai=fake, mode="fast"))
    assert chunks == ["Hello ", "Sam", "!"]
    assert fake.calls == ["gemini-3.8-flash-lite"]
    assert config.get_resolved_model("fast") == "gemini-3.8-flash-lite"


def test_streaming_quota_falls_through_before_first_chunk():
    fake = StreamingFakeGenAI(
        listed=LISTED,
        behaviour={"gemini-3.8-flash-lite": ResourceExhausted("429 quota")},
    )
    chunks = list(config.generate_text_stream("hi", genai=fake, mode="fast"))
    assert "".join(chunks) == "Hello Sam!"
    assert fake.calls == ["gemini-3.8-flash-lite", "gemini-2.5-flash-lite"]


def test_streaming_without_sdk_stream_support_falls_back():
    fake = FakeGenAI(listed=LISTED)  # generate_content has no stream kwarg
    chunks = list(config.generate_text_stream("hi", genai=fake, mode="fast"))
    assert chunks == ["reply from gemini-3.8-flash-lite"]


def test_warmup_runs_discovery_once_in_background(monkeypatch):
    fake = FakeGenAI(listed=LISTED)
    monkeypatch.setattr(
        config, "_ensure_discovery",
        lambda genai=None, deadline=None, api_key=None: _real_ensure(fake, api_key),
    )
    real = config.__dict__["_ensure_discovery"]
    assert config.warm_up_discovery("fake-test-key") is True
    assert config.warm_up_discovery("fake-test-key") is False  # no duplicate
    for _ in range(100):
        if config._discovered_models is not None:
            break
        time.sleep(0.02)
    assert config._discovered_models  # populated by warm-up thread
    assert fake.list_calls == 1


def _real_ensure(fake, api_key):
    # Call the genuine implementation with the fake SDK injected.
    import modules.config as cfg

    orig = cfg._ensure_discovery
    try:
        # Temporarily restore via closure over the saved original:
        return _ORIGINAL_ENSURE(genai=fake, api_key=api_key)
    finally:
        cfg._ensure_discovery = orig


_ORIGINAL_ENSURE = config._ensure_discovery


def test_warmup_no_key_no_thread():
    assert config.warm_up_discovery(None) is False
    assert config.warm_up_discovery("") is False


def test_session_restored_resolved_model_tried_first():
    config.set_resolved_model("fast", "gemini-2.0-flash-lite")
    fake = FakeGenAI(listed=LISTED)
    assert config.generate_text("hi", genai=fake, mode="fast") == (
        "reply from gemini-2.0-flash-lite"
    )
    assert fake.calls == ["gemini-2.0-flash-lite"]


def test_chat_prompt_is_lean():
    history = [
        {"role": "user", "content": f"turn{i} " + "x" * 2000} for i in range(20)
    ]
    prompt = tools._chat_prompt(history, "question?")
    assert "turn19" in prompt and "turn13" not in prompt  # last 6 only
    assert len(prompt) < 4500  # clipped turns, short persona
    assert "step by step" not in prompt


# ---------------- Groq provider ----------------

class FakeResponse:
    def __init__(self, lines=None, payload=None):
        self._lines = lines or []
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload

    def iter_lines(self, decode_unicode=True):
        return iter(self._lines)


def _sse(*parts):
    lines = [
        "data: " + json.dumps({"choices": [{"delta": {"content": p}}]})
        for p in parts
    ]
    return lines + ["data: [DONE]"]


def test_groq_is_default_when_keyed(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    assert providers.default_provider() == "Groq"
    assert providers.available_providers()[0] == "Groq"
    monkeypatch.delenv("GROQ_API_KEY")
    assert providers.default_provider() == "Gemini"


def test_groq_streaming_sse_and_fast_model(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.delenv("GROQ_FAST_MODEL", raising=False)
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        seen.update(url=url, payload=json, stream=stream)
        return FakeResponse(lines=_sse("Hel", "lo", "!"))

    monkeypatch.setattr(providers.requests, "post", fake_post)
    chunks = list(providers.generate_stream("hi", provider="Groq", mode="fast"))
    assert chunks == ["Hel", "lo", "!"]
    assert seen["payload"]["model"] == "llama-3.1-8b-instant"
    assert seen["payload"]["stream"] is True
    assert seen["stream"] is True


def test_groq_quality_model_configurable(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")
    monkeypatch.setenv("GROQ_MODEL", "custom-model-x")
    seen = {}

    def fake_post(url, headers=None, json=None, timeout=None, stream=False):
        seen.update(payload=json)
        return FakeResponse(
            payload={"choices": [{"message": {"content": " answer "}}]}
        )

    monkeypatch.setattr(providers.requests, "post", fake_post)
    assert providers.generate("hi", provider="Groq", mode="quality") == "answer"
    assert seen["payload"]["model"] == "custom-model-x"


def test_groq_failure_falls_back_to_gemini_stream(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fake-groq-key")

    def boom(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(providers.requests, "post", boom)
    monkeypatch.setattr(
        providers, "generate_text_stream", lambda prompt, mode="fast": iter(["gemini!"])
    )
    assert list(providers.generate_stream("hi", provider="Groq")) == ["gemini!"]


def test_smart_chat_stream_uses_fast_mode(monkeypatch):
    seen = {}

    def fake_stream(prompt, provider="Gemini", mode="fast"):
        seen.update(provider=provider, mode=mode)
        yield "ok"

    monkeypatch.setattr(tools, "generate_stream", fake_stream)
    assert list(tools.smart_chat_stream([], "hi", provider="Groq")) == ["ok"]
    assert seen == {"provider": "Groq", "mode": "fast"}
