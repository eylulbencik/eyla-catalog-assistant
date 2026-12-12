import socket
from types import SimpleNamespace

import groq
import httpcore
import httpx
import httpx2
import pytest

import eyla
from eyla.fallback import AllWritersFailed, FallbackWriter
from eyla.gemini_writer import GeminiError, GeminiIntroWriter
from eyla.groq_writer import GroqError, GroqIntroWriter
from eyla.models import Product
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

    def generate_content(model, contents):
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
        writer.write_short(None, "p")
    assert sleeps == [1, 2, 4]


# --- FallbackWriter moves on, and reports every provider --------------------------------------

class Raises:
    def __init__(self, name, error):
        self.name, self.error = name, error

    def write_intro(self, product, prompt):
        raise self.error

    write_short = write_intro


class Fine:
    name = "b"

    def write_intro(self, product, prompt):
        return "b-intro"


def test_fallback_moves_on_after_a_raw_network_error():
    writer = FallbackWriter([Raises("a", httpx2.ConnectError("dns")), Fine()])
    assert writer.write_intro(None, "p") == "b-intro"
    assert writer.providers == {"intro": "b"}


def test_all_providers_unreachable_gives_one_short_message():
    writer = FallbackWriter(
        [Raises("gemini", httpx2.ConnectError("dns")), Raises("groq", WriterError("network error"))]
    )
    with pytest.raises(AllWritersFailed) as e:
        writer.write_intro(None, "p")
    assert str(e.value) == "All AI providers failed: gemini: network error; groq: network error"


# --- the CLI prints one line and exits 1, no traceback -----------------------------------------

PRODUCT = Product(
    id=7, name="Test", status="publish", price=None, categories=[], stone_types=[],
    bracelet_sizes=[], necklace_lengths=[], clasp_types=[], extension_chain=[], image_urls=[],
    description="<p>old</p>", short_description="old short",
)


class FakeWoo:
    @classmethod
    def from_env(cls):
        return cls()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_product(self, product_id):
        return PRODUCT


@pytest.fixture
def offline_cli(monkeypatch, tmp_path):
    monkeypatch.setattr(eyla, "WooClient", FakeWoo)
    monkeypatch.setattr(eyla, "BACKUP_DB", tmp_path / "data" / "b.sqlite")
    writer = FallbackWriter(
        [Raises("gemini", httpx2.ConnectError("Temporary failure in name resolution")),
         Raises("groq", WriterError("network error"))]
    )
    monkeypatch.setattr(eyla, "_build_writer", lambda console: writer)


@pytest.mark.parametrize("command", [eyla._apply, eyla._draft])
def test_cli_prints_one_readable_error_and_exits_1(offline_cli, capsys, command):
    with pytest.raises(SystemExit) as e:
        command(["7"] if command is eyla._apply else "7")
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "Traceback" not in out
    assert "All AI providers failed" in out
    assert "gemini: network error" in out and "groq: network error" in out
