"""No HTTP call may wait forever: every client has a timeout, and a hung request fails readably."""

import socket

import httpx
import httpx2
import pytest

from eyla.gemini_writer import GeminiError, GeminiIntroWriter
from eyla.groq_writer import GroqError, GroqIntroWriter
from eyla.woo_client import WooClient, WooError


@pytest.fixture
def silent_server(monkeypatch):
    """A local server that accepts connections and never answers."""
    for name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    with socket.create_server(("127.0.0.1", 0)) as server:
        url = f"http://127.0.0.1:{server.getsockname()[1]}"
        monkeypatch.setenv("GROQ_BASE_URL", url)
        monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", url)
        yield url


CALLS = {
    "woo_get": lambda url, **kw: WooClient(url, "u", "p", **kw).get_product(1),
    "woo_put": lambda url, **kw: WooClient(url, "u", "p", **kw).update_content(1, "d", "s", []),
    "gemini": lambda url, **kw: GeminiIntroWriter("key", sleep=lambda _: None, **kw).write_intro(None, "p"),
    "groq": lambda url, **kw: GroqIntroWriter("key", sleep=lambda _: None, **kw).write_intro(None, "p"),
}


@pytest.mark.parametrize("call", CALLS.values(), ids=CALLS)
def test_every_request_is_sent_with_a_timeout_of_at_most_60_seconds(silent_server, monkeypatch, call):
    sent: list[dict] = []

    for library in (httpx, httpx2):
        def send(self, request, *args, _library=library, **kwargs):
            sent.append(request.extensions["timeout"])
            raise _library.ReadTimeout("slow", request=request)

        monkeypatch.setattr(library.Client, "send", send)

    with pytest.raises((WooError, GeminiError, GroqError)):
        call(silent_server)
    assert sent
    for timeout in sent:
        assert set(timeout) == {"connect", "read", "write", "pool"}
        assert all(value is not None and 0 < value <= 60 for value in timeout.values())


@pytest.mark.parametrize(
    ("name", "error", "message"),
    [
        ("woo_get", WooError, "no response within 0.2 seconds"),
        ("woo_put", WooError, "may or may not have been saved"),
        ("gemini", GeminiError, "timed out"),
        ("groq", GroqError, "timed out"),
    ],
)
def test_a_hung_request_fails_with_a_clear_error(silent_server, name, error, message):
    with pytest.raises(error, match=message):
        CALLS[name](silent_server, timeout=0.2)


@pytest.mark.parametrize("name", ["gemini", "groq"])
def test_a_hung_llm_request_is_retried_as_transient(silent_server, name):
    sleeps: list[float] = []
    writer = {"gemini": GeminiIntroWriter, "groq": GroqIntroWriter}[name]("key", sleep=sleeps.append, timeout=0.2)
    with pytest.raises((GeminiError, GroqError), match="gave up after 3 retries"):
        writer.write_intro(None, "p")
    assert sleeps == [1, 2, 4]
