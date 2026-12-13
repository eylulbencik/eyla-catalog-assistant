from types import SimpleNamespace

import groq
import httpx
import pytest
from google.genai import errors as genai_errors

from eyla.gemini_writer import GeminiError, GeminiIntroWriter
from eyla.groq_writer import GroqError, GroqIntroWriter
from eyla.retry import TransientError, WriterError, with_retry

REQ = httpx.Request("POST", "https://example.invalid")


def flaky(failures: list[Exception], result: str = "ok"):
    """A function that raises the given errors one by one, then returns result."""
    calls: list[int] = []

    def fn() -> str:
        calls.append(1)
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        return result

    fn.calls = calls
    return fn


# --- the shared retry helper ---------------------------------------------------------------

def test_transient_errors_are_retried_then_succeed():
    sleeps: list[float] = []
    fn = flaky([TransientError("429"), TransientError("503")])
    assert with_retry(fn, sleep=sleeps.append) == "ok"
    assert len(fn.calls) == 3
    assert sleeps == [1, 2]


def test_gives_up_after_three_retries_with_exponential_backoff():
    sleeps: list[float] = []
    fn = flaky([TransientError("503")] * 10)
    with pytest.raises(TransientError):
        with_retry(fn, sleep=sleeps.append)
    assert len(fn.calls) == 4  # first try + 3 retries
    assert sleeps == [1, 2, 4]


def test_non_transient_error_is_not_retried():
    sleeps: list[float] = []
    fn = flaky([ValueError("bad request")])
    with pytest.raises(ValueError):
        with_retry(fn, sleep=sleeps.append)
    assert len(fn.calls) == 1 and sleeps == []


# --- both writers use it and classify their SDK errors the same way ------------------------

def gemini_with(*outcomes):
    sleeps: list[float] = []
    writer = GeminiIntroWriter("key", sleep=sleeps.append)
    queue = list(outcomes)
    calls: list[int] = []

    def generate_content(model, contents, config=None):
        calls.append(1)
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return SimpleNamespace(text=outcome)

    writer._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    return writer, calls, sleeps


def groq_with(*outcomes):
    sleeps: list[float] = []
    writer = GroqIntroWriter("key", sleep=sleeps.append)
    queue = list(outcomes)
    calls: list[int] = []

    def create(**kwargs):
        calls.append(kwargs)
        outcome = queue.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        message = SimpleNamespace(content=outcome)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    writer._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return writer, calls, sleeps


def groq_status(cls, code):
    return cls("err", response=httpx.Response(code, request=REQ), body=None)


@pytest.mark.parametrize("code", [429, 500, 502, 503, 504])
def test_gemini_retries_transient_http_codes(code):
    writer, calls, sleeps = gemini_with(genai_errors.APIError(code, {}), " hello ")
    assert writer.write_intro(None, "p") == "hello"
    assert len(calls) == 2 and sleeps == [1]


def test_gemini_retries_timeouts():
    writer, calls, _ = gemini_with(httpx.ReadTimeout("slow"), "hello")
    assert writer.write_short(None, "p") == "hello"
    assert len(calls) == 2


@pytest.mark.parametrize("code", [400, 401, 403, 404])
def test_gemini_does_not_retry_other_errors(code):
    writer, calls, sleeps = gemini_with(genai_errors.APIError(code, {}), "never reached")
    with pytest.raises(GeminiError, match=str(code)):
        writer.write_intro(None, "p")
    assert len(calls) == 1 and sleeps == []


def test_gemini_error_after_exhausted_retries_is_a_writer_error():
    writer, calls, sleeps = gemini_with(*[genai_errors.APIError(503, {})] * 4)
    with pytest.raises(WriterError, match="503"):
        writer.write_intro(None, "p")
    assert len(calls) == 4 and sleeps == [1, 2, 4]


@pytest.mark.parametrize(
    ("cls", "code"),
    [(groq.RateLimitError, 429), (groq.InternalServerError, 500), (groq.InternalServerError, 502),
     (groq.InternalServerError, 503), (groq.InternalServerError, 504)],
)
def test_groq_retries_transient_http_codes(cls, code):
    writer, calls, sleeps = groq_with(groq_status(cls, code), " hello ")
    assert writer.write_intro(None, "p") == "hello"
    assert len(calls) == 2 and sleeps == [1]


def test_groq_retries_timeouts():
    writer, calls, _ = groq_with(groq.APITimeoutError(request=REQ), "hello")
    assert writer.write_short(None, "p") == "hello"
    assert len(calls) == 2


def test_groq_does_not_retry_other_errors():
    writer, calls, sleeps = groq_with(groq_status(groq.BadRequestError, 400), "never reached")
    with pytest.raises(GroqError, match="400"):
        writer.write_intro(None, "p")
    assert len(calls) == 1 and sleeps == []


def test_groq_sends_prompt_as_user_message_to_the_configured_model():
    writer, calls, _ = groq_with("hello")
    writer.write_intro(None, "the prompt")
    assert calls[0]["messages"] == [{"role": "user", "content": "the prompt"}]
    assert calls[0]["model"]


def test_groq_empty_response_is_an_error():
    writer, _, _ = groq_with("   ")
    with pytest.raises(GroqError, match="empty"):
        writer.write_intro(None, "p")


def test_groq_from_env_reads_key_and_model(monkeypatch):
    monkeypatch.setattr("eyla.groq_writer.load_dotenv", lambda: None)
    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.setenv("GROQ_MODEL", "some/model")
    assert "some/model" in repr(GroqIntroWriter.from_env())


def test_groq_from_env_without_key_names_the_variable(monkeypatch):
    monkeypatch.setattr("eyla.groq_writer.load_dotenv", lambda: None)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(GroqError, match="GROQ_API_KEY"):
        GroqIntroWriter.from_env()
