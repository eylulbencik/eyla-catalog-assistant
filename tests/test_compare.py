import io
from pathlib import Path

import pytest
from rich.console import Console

import eyla
from eyla.compare import compare_models, render_comparison
from eyla.generator import SuggestionGenerator
from eyla.models import Product
from eyla.retry import WriterError

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
PRODUCT = Product(
    id=7, name="Test Bileklik", status="publish", price=None, categories=["Bileklik"], stone_types=["Tatlı Su İncisi"],
    bracelet_sizes=[], necklace_lengths=[], clasp_types=[], extension_chain=[], image_urls=[],
    description="<p>old</p>", short_description="old short",
)


class Writer:
    def __init__(self, intro="Zarif bir giriş", short="Gerçek tatlı su incilerinden oluşan bileklik, sade ve zarif görünür.", error=None):
        self.intro, self.short, self.error = intro, short, error

    def write_intro(self, product, prompt):
        if self.error:
            raise self.error
        return self.intro

    def write_short(self, product, prompt):
        return self.short


def generator_for(writers: dict):
    def make(model: str) -> SuggestionGenerator:
        return SuggestionGenerator(
            CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json",
            writers[model], CONFIG_DIR / "examples.json",
        )

    return make


def ticking_clock(*times):
    it = iter(times)
    return lambda: next(it)


def test_each_model_gets_its_own_draft_and_timing():
    writers = {"m1": Writer(intro="Birinci giriş"), "m2": Writer(intro="İkinci giriş")}
    results = compare_models(PRODUCT, ["m1", "m2"], generator_for(writers), clock=ticking_clock(0.0, 1.5, 2.0, 6.0))
    assert [r.model for r in results] == ["m1", "m2"]
    assert "Birinci giriş" in results[0].intro and "İkinci giriş" in results[1].intro
    assert [r.seconds for r in results] == [1.5, 4.0]
    assert all(r.error is None and r.banned == [] for r in results)
    assert all("gerçek tatlı su incileriyle hazırlanan bileklik" in r.short.lower() for r in results)


def test_banned_hits_are_listed_per_model():
    writers = {"clean": Writer(), "dirty": Writer(intro="Kusurlu bir parça")}
    results = compare_models(PRODUCT, ["clean", "dirty"], generator_for(writers), clock=ticking_clock(*range(4)))
    assert results[0].banned == []
    assert any("kusur" in hit for hit in results[1].banned)


def test_one_failing_model_does_not_stop_the_others():
    writers = {"bad": Writer(error=WriterError("model not found")), "good": Writer()}
    results = compare_models(PRODUCT, ["bad", "good"], generator_for(writers), clock=ticking_clock(*range(4)))
    assert results[0].error == "model not found" and results[0].intro == ""
    assert results[1].error is None and results[1].intro


def test_comparison_table_shows_models_texts_time_and_banned_hits():
    writers = {"m1": Writer(), "m2": Writer(intro="Kusurlu bir parça")}
    results = compare_models(PRODUCT, ["m1", "m2"], generator_for(writers), clock=ticking_clock(0, 1.5, 2, 4.25))
    buf = io.StringIO()
    render_comparison(results, PRODUCT, Console(file=buf, width=200))
    out = buf.getvalue()
    for expected in ("m1", "m2", "1.5s", "2.2s", "Zarif bir giriş", "kusur (worrying)", "none", "günlük kombinleri tamamlar"):
        assert expected in out


# --- the CLI command ---------------------------------------------------------------------------------

class ReadOnlyWoo:
    """Has no update_texts at all: any attempt to write fails loudly."""

    @classmethod
    def from_env(cls):
        return cls()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_product(self, product_id):
        return PRODUCT

    def __getattr__(self, name):  # anything else, e.g. update_texts, is a bug
        raise AssertionError(f"compare must be read-only, but called client.{name}")


@pytest.fixture
def compare_cli(monkeypatch, tmp_path):
    backup_db = tmp_path / "data" / "b.sqlite"
    monkeypatch.setattr(eyla, "WooClient", ReadOnlyWoo)
    monkeypatch.setattr(eyla, "BACKUP_DB", backup_db)

    def no_backup(*args, **kwargs):
        raise AssertionError("compare must not touch the backup store")

    monkeypatch.setattr(eyla, "BackupStore", no_backup)
    made: list[str] = []

    class FakeGroq:
        @classmethod
        def from_env(cls, model=None):
            made.append(model)
            return Writer(intro=f"intro from {model}")

    monkeypatch.setattr(eyla, "GroqIntroWriter", FakeGroq)
    return made, backup_db


@pytest.mark.parametrize("flag", [["--models", "m1,m2,m3"], ["--models=m1,m2,m3"]])
def test_compare_runs_each_model_and_never_writes(compare_cli, capsys, flag):
    made, backup_db = compare_cli
    eyla._compare(["7", *flag])
    out = capsys.readouterr().out
    assert made == ["m1", "m2", "m3"]
    assert all(f"intro from {m}" in out for m in made)
    assert not backup_db.exists() and not backup_db.parent.exists()


@pytest.mark.parametrize("args", [["7"], ["7", "--models"], ["7", "--models", ""], ["--models", "a"]])
def test_compare_needs_a_product_id_and_models(compare_cli, args):
    with pytest.raises(SystemExit) as e:
        eyla._compare(args)
    assert e.value.code == 2


def test_compare_without_groq_key_is_a_clear_error(compare_cli, capsys, monkeypatch):
    from eyla.groq_writer import GroqError

    class NoKey:
        @classmethod
        def from_env(cls, model=None):
            raise GroqError("Missing variable in .env: GROQ_API_KEY")

    monkeypatch.setattr(eyla, "GroqIntroWriter", NoKey)
    with pytest.raises(SystemExit) as e:
        eyla._compare(["7", "--models", "m1"])
    assert e.value.code == 1
    assert "GROQ_API_KEY" in capsys.readouterr().out
