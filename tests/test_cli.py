import groq
import httpx
import httpx2
import pytest

import eyla
from eyla.groq_writer import GroqError
from eyla.models import Product
from eyla.retry import WriterError

PRODUCT = Product(
    id=7, name="Test", status="publish", price=None, categories=["Bileklik"], stone_types=["Tatlı Su İncisi"],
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
    def __init__(self, error=None):
        self.error, self.calls = error, 0

    def write_intro(self, product, prompt):
        if prompt.startswith("Write the short"):  # not a generation of its own
            return "Sade bir cümle."
        self.calls += 1
        if self.error:
            raise self.error
        return "Zarif bir giriş"


@pytest.fixture
def cli(monkeypatch, tmp_path):
    """gemini fails, groq works. Returns the two writers."""
    monkeypatch.setattr(eyla, "WooClient", FakeWoo)
    monkeypatch.setattr(eyla, "BACKUP_DB", tmp_path / "data" / "b.sqlite")
    gemini, groq_writer = Writer(error=WriterError("gemini down")), Writer()
    monkeypatch.setattr(eyla, "PROVIDERS", {"gemini": lambda: gemini, "groq": lambda: groq_writer})
    return gemini, groq_writer


@pytest.mark.parametrize("run", [lambda a: eyla._apply(a), lambda a: eyla._draft(a)], ids=["apply", "draft"])
def test_fallback_provider_is_named_once_and_warned_about(cli, capsys, run):
    gemini, groq_writer = cli
    run(["7"])
    out = capsys.readouterr().out
    assert out.count("Written by: groq") == 1
    assert FALLBACK_WARNING in out
    assert gemini.calls == 1 and groq_writer.calls == 1  # groq wrote the whole draft


@pytest.mark.parametrize(
    "preview", [lambda: eyla._apply(["7"]), lambda: eyla._draft(["7"])], ids=["apply", "draft"]
)
def test_preview_saves_a_draft_that_write_reuses_unless_fresh(cli, capsys, monkeypatch, preview):
    gemini, groq_writer = cli
    gemini.error = None
    monkeypatch.setattr("builtins.input", lambda _: "n")
    preview()
    assert (eyla.DRAFTS_DIR / "7.json").exists()
    eyla._apply(["7", "--write"])
    assert gemini.calls == 1 and "Using saved draft from" in capsys.readouterr().out
    eyla._apply(["7", "--write", "--fresh"])
    assert gemini.calls == 2


def test_draft_prints_the_meta_description_prompt(cli, capsys, monkeypatch):
    product = PRODUCT.model_copy(update={"categories": ["İnci Bileklik"]})
    monkeypatch.setattr(FakeWoo, "get_product", lambda self, product_id: product)
    eyla._draft(["7", "--provider", "groq"])
    out = capsys.readouterr().out
    assert "Meta description prompt" in out and "Write the meta description" in out


def test_draft_says_when_no_meta_description_prompt_was_sent(cli, capsys):
    eyla._draft(["7", "--provider", "groq"])  # category without a product type
    out = capsys.readouterr().out
    assert "Meta description prompt" in out and "Not sent" in out


def test_no_warning_when_the_first_provider_works(cli, capsys):
    gemini, groq_writer = cli
    gemini.error = None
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
    assert "gemini down" in out and "Traceback" not in out and FALLBACK_WARNING not in out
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


    monkeypatch.setitem(eyla.PROVIDERS, "gemini", Offline)
    monkeypatch.setitem(eyla.PROVIDERS, "groq", Offline)
    with pytest.raises(SystemExit) as e:
        run(["7"])
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "Traceback" not in out
    assert "All AI providers failed: gemini: network error; groq: network error" in out


def _marked(pid, provider, description, current):
    import json
    marker = {
        "description": description, "short_description": "kısa",
        "fields": {
            "description": {"provider": provider, "model": "m"},
            "short_description": {"provider": "template", "model": "any-2"},
        },
    }
    return PRODUCT.model_copy(update={
        "id": pid, "name": f"P{pid}", "description": current, "short_description": "kısa",
        "eyla_generated": json.dumps(marker),
    })


def _edits_woo(products):
    class Woo(FakeWoo):
        def list_products(self):
            return products

        def get_product(self, product_id):
            return next(p for p in products if p.id == product_id)

    return Woo


def test_edits_prints_table_and_writes_csv(monkeypatch, tmp_path, capsys):
    products = [_marked(1, "groq", "bir iki", "bir iki"), _marked(2, "gemini", "bir iki", "bir üç"), PRODUCT]
    monkeypatch.setattr(eyla, "WooClient", _edits_woo(products))
    monkeypatch.setattr("sys.argv", ["eyla", "edits", "--csv", str(tmp_path / "e.csv")])
    eyla.main()
    out = capsys.readouterr().out
    assert "P1" in out and "P2" in out and "gemini" in out and "By field and provider" in out
    rows = (tmp_path / "e.csv").read_text().splitlines()
    assert len(rows) == 3 and rows[0].startswith("id,name,status,generated_at,description_provider")
    assert "template" in out and "description" in out and "short_description" in out


def test_edits_show_prints_word_diff(monkeypatch, capsys):
    monkeypatch.setattr(eyla, "WooClient", _edits_woo([_marked(2, "gemini", "bir iki", "bir üç")]))
    monkeypatch.setattr("sys.argv", ["eyla", "edits", "--show", "2"])
    eyla.main()
    out = capsys.readouterr().out
    assert "iki" in out and "üç" in out
