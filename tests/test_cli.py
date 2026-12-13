import groq
import httpx
import httpx2
import pytest

import eyla
from eyla.groq_writer import GroqError
from eyla.models import Product
from eyla.retry import WriterError

PRODUCT = Product(
    id=7, name="Test", status="publish", price=None, categories=[], stone_types=[],
    bracelet_sizes=[], necklace_lengths=[], clasp_types=[], extension_chain=[], image_urls=[],
    description="<p>old</p>", short_description="old short",
)
FALLBACK_WARNING = "Fallback provider wrote this draft, read carefully."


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


class Writer:
    def __init__(self, short_error=None):
        self.short_error, self.calls = short_error, 0

    def write_intro(self, product, prompt):
        self.calls += 1
        return "Zarif bir giriş"

    def write_short(self, product, prompt):
        self.calls += 1
        if self.short_error:
            raise self.short_error
        return "Zarif bir cümle"


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """gemini fails in its short description, groq works. Returns the two writers."""
    monkeypatch.setattr(eyla, "WooClient", FakeWoo)
    monkeypatch.setattr(eyla, "BACKUP_DB", tmp_path / "data" / "b.sqlite")
    gemini, groq_writer = Writer(short_error=WriterError("short down")), Writer()
    monkeypatch.setattr(eyla, "PROVIDERS", {"gemini": lambda: gemini, "groq": lambda: groq_writer})
    return gemini, groq_writer


@pytest.mark.parametrize("run", [lambda a: eyla._apply(a), lambda a: eyla._draft(a)], ids=["apply", "draft"])
def test_fallback_provider_is_named_once_and_warned_about(cli, capsys, run):
    gemini, groq_writer = cli
    run(["7"])
    out = capsys.readouterr().out
    assert out.count("Written by: groq") == 1
    assert FALLBACK_WARNING in out
    assert gemini.calls == 2 and groq_writer.calls == 2  # groq wrote the whole draft


def test_no_warning_when_the_first_provider_works(cli, capsys):
    gemini, groq_writer = cli
    gemini.short_error = None
    eyla._apply(["7"])
    out = capsys.readouterr().out
    assert out.count("Written by: gemini") == 1 and FALLBACK_WARNING not in out
    assert groq_writer.calls == 0


@pytest.mark.parametrize("flag", [["--provider", "gemini"], ["--provider=gemini"]])
@pytest.mark.parametrize("run", [lambda a: eyla._apply(a), lambda a: eyla._draft(a)], ids=["apply", "draft"])
def test_provider_flag_disables_fallback(cli, capsys, run, flag):
    gemini, groq_writer = cli
    with pytest.raises(SystemExit) as e:
        run(["7", *flag])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "short down" in out and "Traceback" not in out and FALLBACK_WARNING not in out
    assert groq_writer.calls == 0  # never used as a fallback


def test_provider_flag_forces_that_provider_without_a_warning(cli, capsys):
    gemini, groq_writer = cli
    eyla._apply(["7", "--provider", "groq"])
    out = capsys.readouterr().out
    assert out.count("Written by: groq") == 1 and FALLBACK_WARNING not in out
    assert gemini.calls == 0


def test_forced_provider_without_key_is_an_error(cli, capsys, monkeypatch):
    def missing():
        raise GroqError("Missing variable in .env: GROQ_API_KEY")

    monkeypatch.setitem(eyla.PROVIDERS, "groq", missing)
    with pytest.raises(SystemExit) as e:
        eyla._apply(["7", "--provider", "groq"])
    assert e.value.code == 1
    assert "GROQ_API_KEY" in capsys.readouterr().out


@pytest.mark.parametrize("args", [["7", "--provider", "openai"], ["7", "--provider"]])
def test_bad_provider_option_is_a_usage_error(cli, capsys, args):
    with pytest.raises(SystemExit) as e:
        eyla._apply(args)
    assert e.value.code == 2


@pytest.mark.parametrize("run", [lambda a: eyla._apply(a), lambda a: eyla._draft(a)], ids=["apply", "draft"])
def test_offline_prints_one_readable_error_and_exits_1(cli, capsys, monkeypatch, run):
    class Offline:
        def write_intro(self, product, prompt):
            raise httpx2.ConnectError("Temporary failure in name resolution")

        write_short = write_intro

    monkeypatch.setitem(eyla.PROVIDERS, "gemini", Offline)
    monkeypatch.setitem(eyla.PROVIDERS, "groq", Offline)
    with pytest.raises(SystemExit) as e:
        run(["7"])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "Traceback" not in out
    assert "All AI providers failed: gemini: network error; groq: network error" in out
