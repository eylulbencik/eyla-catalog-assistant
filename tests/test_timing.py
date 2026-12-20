"""Timing diagnostics: a stderr line per external call with --verbose, the summary table always."""

import httpx
import pytest
from rich.console import Console
from test_cli import FakeWoo

import eyla
from eyla import timing
from eyla.retry import RateLimited, TransientError, WriterError, with_retry
from eyla.woo_client import WooClient, WooError


@pytest.fixture(autouse=True)
def fresh_timer():
    timing.configure(verbose=True)
    yield
    timing.configure(verbose=False)


def lines(capsys) -> list[str]:
    return [line for line in capsys.readouterr().err.splitlines() if line.startswith("[timing]")]


def flaky(*errors):
    """A call that raises the given errors one by one, then answers "text"."""
    pending = list(errors)

    def call():
        if pending:
            raise pending.pop(0)
        return "text"

    return call


# --- with_retry ---------------------------------------------------------------------------------------

def test_every_attempt_and_backoff_is_logged(capsys):
    with timing.watch("llm intro", "description", "gemini", "m1"):
        assert with_retry(flaky(TransientError("HTTP 503"), TransientError("HTTP 500")), sleep=lambda s: None) == "text"
    out = lines(capsys)
    kinds = [(" retry 503" in l, " retry 500" in l, "sleep" in l, l.endswith("| ok")) for l in out]
    assert kinds == [(True, False, False, False), (False, False, True, False), (False, True, False, False),
                     (False, False, True, False), (False, False, False, True)]
    assert "llm intro | description | gemini/m1 | attempt 1 |" in out[0]
    assert "sleep 1.00s" in out[1] and "sleep 2.00s" in out[3]
    assert "attempt 3 |" in out[4]


def test_a_rate_limit_is_logged_as_retry_429_then_gave_up(capsys):
    with timing.watch("llm short", "short_description", "groq", "m2"), pytest.raises(RateLimited):
        with_retry(flaky(RateLimited("HTTP 429"), RateLimited("HTTP 429")), sleep=lambda s: None)
    out = lines(capsys)
    assert "retry 429" in out[0] and "gave up: HTTP 429" in out[2]


def test_a_failure_that_is_not_retried_is_logged_and_still_raised(capsys):
    with timing.watch("llm intro", "description"), pytest.raises(WriterError):
        with_retry(flaky(WriterError("empty response")), sleep=lambda s: None)
    assert "failed: empty response" in lines(capsys)[0]


def test_a_call_without_a_label_is_not_recorded(capsys):
    assert with_retry(flaky(TransientError("HTTP 503")), sleep=lambda s: None) == "text"
    assert lines(capsys) == [] and timing.summary_rows() == []


def test_without_verbose_nothing_is_printed_but_the_summary_still_counts(capsys):
    timing.configure(verbose=False)
    with timing.watch("llm intro", "description", "gemini", "m1"):
        with_retry(flaky(TransientError("HTTP 503")), sleep=lambda s: None)
    assert lines(capsys) == []
    (intro, backoff) = timing.summary_rows()
    assert intro[:4] == ("llm intro", 2, 1, 0) and backoff[0] == "backoff" and backoff[4] == 1.0


# --- guards -------------------------------------------------------------------------------------------

def test_a_guard_rejection_is_logged_with_the_reason_and_counted_once(capsys):
    with timing.watch("llm intro", "description", "gemini", "m1") as watched:
        with_retry(lambda: "text", sleep=lambda s: None)
    watched.rejected(["banned phrase: göz alıcı", "the intro must not start with 'Bu'"])
    out = lines(capsys)
    assert out[1].endswith("guard rejected: banned phrase: göz alıcı; the intro must not start with 'Bu'")
    (row,) = timing.summary_rows()
    assert row[:4] == ("llm intro", 1, 0, 1)  # one attempt, one rejection; the time is not counted twice


def test_generator_logs_regenerations_with_the_guard_reason(capsys):
    from test_intro_guards import Writer, build, make_product  # noqa: PLC0415

    class Timed(Writer):
        name = "fake"

        def write_intro(self, product, prompt):
            return with_retry(lambda: super(Timed, self).write_intro(product, prompt), sleep=lambda s: None)

    build(Timed("Bu bileklik sade.", "Beyaz inci taneleri sade bir bileklik.\n\nHer inci farklıdır ✨")).generate(make_product())
    out = [l for l in lines(capsys) if "llm intro" in l]
    assert any("guard rejected: the intro must not start with 'Bu'" in l and "fake/test-model" in l for l in out)
    assert sum("attempt 1 | " in l and "| ok" in l for l in out) == 2


# --- WooCommerce --------------------------------------------------------------------------------------

def woo(handler) -> WooClient:
    client = WooClient("https://shop.example", "u", "p")
    client._http = httpx.Client(base_url="https://shop.example", transport=httpx.MockTransport(handler))
    return client


def test_woo_requests_are_logged_with_their_outcome(capsys):
    def handler(request):
        if request.method == "PUT":
            return httpx.Response(500)
        return httpx.Response(200, json={"id": 7, "name": "x", "status": "draft", "categories": [], "attributes": [], "images": []})

    client = woo(handler)
    client.get_product(7)
    with pytest.raises(WooError):
        client.update_meta(7, [])
    get, put = lines(capsys)
    assert "woo GET | products/7 | - | attempt 1 |" in get and get.endswith("| ok")
    assert "woo PUT | product 7 (meta_data)" in put and "failed: HTTP 500" in put


# --- summary and CLI ----------------------------------------------------------------------------------

def test_summary_table_has_a_row_per_step(capsys):
    for step in ("llm intro", "llm short", "llm intro"):
        with timing.watch(step, "x"):
            with_retry(lambda: "t", sleep=lambda s: None)
    console = Console(file=open("/dev/null", "w"), record=True, width=100)
    timing.print_summary(console)
    text = console.export_text()
    assert "llm intro" in text and "llm short" in text and "Attempts" in text and "Total (s)" in text


def test_nothing_is_printed_when_no_call_was_recorded():
    console = Console(file=open("/dev/null", "w"), record=True, width=100)
    timing.print_summary(console)
    assert console.export_text() == ""


class RetryingWriter:
    name, model = "groq", "m-test"

    def __init__(self):
        self.failed = False

    def write_intro(self, product, prompt):
        def call():
            if not self.failed:
                self.failed = True
                raise TransientError("HTTP 503")
            return "Sade bir cümle." if prompt.startswith("Write the short") else "Zarif bir giriş"

        return with_retry(call, sleep=lambda s: None)


@pytest.fixture
def cli(monkeypatch, tmp_path):
    monkeypatch.setattr(eyla, "WooClient", FakeWoo)
    monkeypatch.setattr(eyla, "BACKUP_DB", tmp_path / "data" / "b.sqlite")
    monkeypatch.setattr(eyla, "PROVIDERS", {"groq": RetryingWriter})


@pytest.mark.parametrize("command", [eyla._draft, eyla._apply], ids=["draft", "apply"])
def test_verbose_prints_a_line_per_call_and_the_summary(cli, capsys, command):
    command(["7", "--provider", "groq", "--verbose"])
    err = capsys.readouterr().err
    assert "[timing] llm intro | description | groq/m-test | attempt 1 |" in err and "retry 503" in err
    assert "slept after attempt 1" in err and "Timing" in err and "Attempts" in err


@pytest.mark.parametrize("command", [eyla._draft, eyla._apply], ids=["draft", "apply"])
def test_without_verbose_only_the_summary_is_printed(cli, capsys, command):
    command(["7", "--provider", "groq"])
    err = capsys.readouterr().err
    assert "[timing]" not in err and "Timing" in err and "llm intro" in err


def test_the_verbose_flag_is_not_taken_for_a_product_id(cli, capsys):
    eyla._draft(["--verbose", "7", "--provider", "groq"])  # would be a usage error if it stayed in the ids
    assert "Timing" in capsys.readouterr().err
