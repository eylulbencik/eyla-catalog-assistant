from types import SimpleNamespace

import pytest

from eyla.gemini_writer import GeminiError, GeminiIntroWriter
from eyla.groq_writer import GroqError, GroqIntroWriter


def gemini_capturing(writer: GeminiIntroWriter) -> list:
    configs: list = []

    def generate_content(model, contents, config=None):
        configs.append(config)
        return SimpleNamespace(text="ok")

    writer._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return configs


def groq_capturing(writer: GroqIntroWriter) -> list:
    calls: list = []

    def create(**kwargs):
        calls.append(kwargs)
        message = SimpleNamespace(content="ok")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    writer._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return calls


@pytest.fixture(autouse=True)
def no_dotenv(monkeypatch):
    monkeypatch.setattr("eyla.gemini_writer.load_dotenv", lambda: None)
    monkeypatch.setattr("eyla.groq_writer.load_dotenv", lambda: None)
    for var in ("GEMINI_TEMPERATURE", "GROQ_TEMPERATURE", "GEMINI_MODEL", "GROQ_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GROQ_API_KEY", "k")


def test_gemini_sends_temperature_0_4_by_default():
    writer = GeminiIntroWriter.from_env()
    configs = gemini_capturing(writer)
    writer.write_intro(None, "p")
    writer.write_short(None, "p")
    assert [c.temperature for c in configs] == [0.4, 0.4]


def test_groq_sends_temperature_0_4_by_default():
    writer = GroqIntroWriter.from_env()
    calls = groq_capturing(writer)
    writer.write_intro(None, "p")
    writer.write_short(None, "p")
    assert [c["temperature"] for c in calls] == [0.4, 0.4]


def test_gemini_temperature_is_configurable(monkeypatch):
    monkeypatch.setenv("GEMINI_TEMPERATURE", "0.9")
    writer = GeminiIntroWriter.from_env()
    configs = gemini_capturing(writer)
    writer.write_intro(None, "p")
    assert configs[0].temperature == 0.9


def test_groq_temperature_is_configurable(monkeypatch):
    monkeypatch.setenv("GROQ_TEMPERATURE", "0")
    writer = GroqIntroWriter.from_env()
    calls = groq_capturing(writer)
    writer.write_intro(None, "p")
    assert calls[0]["temperature"] == 0.0


@pytest.mark.parametrize("value", ["hot", "-0.1", "2.5"])
def test_invalid_temperature_is_a_clear_error(monkeypatch, value):
    monkeypatch.setenv("GEMINI_TEMPERATURE", value)
    monkeypatch.setenv("GROQ_TEMPERATURE", value)
    with pytest.raises(GeminiError, match="GEMINI_TEMPERATURE"):
        GeminiIntroWriter.from_env()
    with pytest.raises(GroqError, match="GROQ_TEMPERATURE"):
        GroqIntroWriter.from_env()


def test_groq_from_env_can_override_the_model():
    assert "some/model" in repr(GroqIntroWriter.from_env("some/model"))
