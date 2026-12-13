import socket
from types import SimpleNamespace

import groq
import httpcore
import httpx
import httpx2
import pytest

from eyla.gemini_writer import GeminiError, GeminiIntroWriter
from eyla.groq_writer import GroqError, GroqIntroWriter
from eyla.retry import TransientError, WriterError, with_retry

REQ = httpx.Request("POST", "https://example.invalid")

NETWORK_ERRORS = [
    httpx.ConnectError("Temporary failure in name resolution"),
    httpx.ConnectTimeout("timed out"),
    httpx.ReadError("reset"),
    httpx2.ConnectError("Temporary failure in name resolution"),
    httpx2.ReadTimeout("timed out"),
    httpcore.ConnectError("refused"),
    httpcore.ReadTimeout("timed out"),
    ConnectionResetError("reset by peer"),
    TimeoutError("timed out"),
    socket.gaierror(-3, "Temporary failure in name resolution"),
]
IDS = [type(e).__module__.split(".")[0] + "." + type(e).__name__ for e in NETWORK_ERRORS]


def failing_then(error: Exception, times: int, result: str = "ok"):
    calls: list[int] = []

    def fn() -> str:
        calls.append(1)
        if len(calls) <= times:
            raise error
        return result

    fn.calls = calls
    return fn


# --- with_retry treats network errors as transient -----------------------------------------

@pytest.mark.parametrize("error", NETWORK_ERRORS, ids=IDS)
def test_network_error_is_retried_then_succeeds(error):
    sleeps: list[float] = []
    fn = failing_then(error, 2)
    assert with_retry(fn, sleep=sleeps.append) == "ok"
    assert len(fn.calls) == 3 and sleeps == [1, 2]


@pytest.mark.parametrize("error", NETWORK_ERRORS, ids=IDS)
def test_persistent_network_error_becomes_a_transient_error_after_three_retries(error):
    sleeps: list[float] = []
    fn = failing_then(error, 99)
    with pytest.raises(TransientError, match="network error"):
        with_retry(fn, sleep=sleeps.append)
    assert len(fn.calls) == 4 and sleeps == [1, 2, 4]


def test_unrelated_errors_still_propagate_untouched():
    fn = failing_then(KeyError("bug"), 99)
    with pytest.raises(KeyError):
        with_retry(fn, sleep=lambda _: None)
    assert len(fn.calls) == 1


# --- the writers turn them into a short WriterError ----------------------------------------

def test_gemini_network_failure_is_a_short_writer_error():
    sleeps: list[float] = []
    writer = GeminiIntroWriter("key", sleep=sleeps.append)

    def generate_content(model, contents, config=None):
        raise httpx2.ConnectError("Temporary failure in name resolution")

    writer._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    with pytest.raises(GeminiError, match="network error") as e:
        writer.write_intro(None, "p")
    assert isinstance(e.value, WriterError)
    assert "name resolution" not in str(e.value)
    assert sleeps == [1, 2, 4]


def test_groq_connection_error_is_retried_and_ends_as_a_writer_error():
    sleeps: list[float] = []
    writer = GroqIntroWriter("key", sleep=sleeps.append)

    def create(**kwargs):
        raise groq.APIConnectionError(request=REQ)

    writer._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    with pytest.raises(GroqError, match="network error"):
        writer.write_intro(None, "p")
    assert sleeps == [1, 2, 4]
