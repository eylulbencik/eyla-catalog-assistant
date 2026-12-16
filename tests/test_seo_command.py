"""`eyla seo`: fill only the empty Yoast fields, never the texts."""

import json

import pytest
from rich.console import Console
from test_autofill import FIXED_NOW, FakeClient, NullStore, generator, make_product
from test_seo import GOOD, METADESC, TITLE, FOCUSKW, Writer, make_generator

import eyla
from eyla.apply import Outcome
from eyla.autofill import ineligible_reason, run_autofill
from eyla.drafts import DraftStore
from eyla.edits import analyze_product
from eyla.fallback import FallbackGenerator
from eyla.models import Product
from eyla.seo_fill import fill_all_missing, fill_seo


def product(pid=1, status="publish", yoast=None, marker=None, **kw) -> Product:
    base = dict(
        id=pid, name=f"Ürün {pid}", status=status, price=None, categories=["İnci Bileklik"],
        stone_types=["Hematit"], bracelet_sizes=["17 cm"], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[], description="<p>Annemin metni</p>", short_description="<p>Kısa metin</p>",
        yoast=yoast or {}, eyla_generated=marker, meta_keys=["_eyla_generated"] if marker else [],
    )
    return Product(**{**base, **kw})


class Shop:
    """update_meta is the only write; it behaves like WooCommerce (merges meta by key)."""

    def __init__(self, *products, mangle=None) -> None:
        self.products = {p.id: p for p in products}
        self.puts: list[tuple[int, list[dict]]] = []
        self.mangle = mangle or (lambda value: value)

    def list_products(self):
        return list(self.products.values())

    def get_product(self, product_id):
        return self.products[product_id]

    def update_meta(self, product_id, meta_data):
        self.puts.append((product_id, meta_data))
        current = self.products[product_id]
        names = {FOCUSKW: "focus_keyphrase", TITLE: "seo_title", METADESC: "meta_description"}
        yoast = dict(current.yoast)
        marker = current.eyla_generated
        for item in meta_data:
            if item["key"] in names:
                yoast[names[item["key"]]] = self.mangle(item["value"])
            else:
                marker = item["value"]
        self.products[product_id] = current.model_copy(
            update={"yoast": yoast, "eyla_generated": marker, "meta_keys": ["_eyla_generated"]}
        )


class Backups:
    def __init__(self, fail=False) -> None:
        self.saved: list[tuple[int, dict]] = []
        self.fail = fail

    def save(self, product_id, fields):
        if self.fail:
            raise OSError("disk full")
        self.saved.append((product_id, fields))


def chain(writer=None, name="gemini") -> FallbackGenerator:
    return FallbackGenerator([(name, make_generator(writer))])


@pytest.fixture
def run(tmp_path):
    drafts = DraftStore(tmp_path / "seo")

    def run(shop, pid=1, *, write=True, answer="y", writer=None, backups=None, fresh=False):
        console = Console(record=True, width=200)
        asked: list[str] = []
        outcome = fill_seo(
            shop, chain(writer), backups or Backups(), pid, write=write,
            ask=lambda q: asked.append(q) or answer, console=console, drafts=drafts, fresh=fresh,
            now=lambda: FIXED_NOW,
        )
        return outcome, console.export_text(), asked

    run.drafts = drafts
    return run


def marker_of(shop, pid=1) -> dict:
    return json.loads(shop.products[pid].eyla_generated)


def test_dry_run_shows_the_fields_and_writes_nothing(run):
    shop, backups = Shop(product()), Backups()
    outcome, log, asked = run(shop, write=False, backups=backups)
    assert outcome is Outcome.DRY_RUN and shop.puts == [] and backups.saved == [] and asked == []
    assert "hematit bileklik" in log and GOOD[:40] in log and run.drafts.path(1).exists()


@pytest.mark.parametrize("status", ["publish", "draft"])
def test_write_sends_only_meta_keys_after_a_backup_and_keeps_the_texts(run, status):
    shop, backups = Shop(product(status=status)), Backups()
    outcome, _, asked = run(shop, backups=backups)
    assert outcome is Outcome.WRITTEN and len(asked) == 1
    assert [m["key"] for m in shop.puts[0][1]] == [FOCUSKW, TITLE, METADESC, "_eyla_generated"]
    assert backups.saved[0][1][METADESC] == ""
    assert shop.products[1].description == "<p>Annemin metni</p>"
    marker = marker_of(shop)
    assert "description" not in marker and "short_description" not in marker
    assert marker["fields"]["meta_description"]["provider"] == "gemini"
    assert marker["fields"]["seo_title"] == {"provider": "code", "model": ""}
    assert not run.drafts.path(1).exists()


@pytest.mark.parametrize("answer", ["n", "", "yes"])
def test_anything_but_y_writes_nothing(run, answer):
    shop = Shop(product())
    outcome, _, _ = run(shop, answer=answer)
    assert outcome is Outcome.DECLINED and shop.puts == []


def test_failed_backup_blocks_the_write(run):
    shop = Shop(product())
    outcome, _, _ = run(shop, backups=Backups(fail=True))
    assert outcome is Outcome.BACKUP_FAILED and shop.puts == []


def test_only_empty_fields_are_filled(run):
    shop = Shop(product(yoast={"seo_title": "Elle"}))
    run(shop)
    assert [m["key"] for m in shop.puts[0][1]] == [FOCUSKW, METADESC, "_eyla_generated"]
    assert shop.products[1].yoast["seo_title"] == "Elle"


def test_nothing_empty_means_no_llm_call_and_no_write(run):
    writer = Writer()
    full = {"focus_keyphrase": "a", "seo_title": "b", "meta_description": "c"}
    shop = Shop(product(yoast=full))
    outcome, log, asked = run(shop, writer=writer)
    assert outcome is Outcome.NOTHING and writer.meta_prompts == [] and shop.puts == [] and asked == []


def test_a_field_filled_while_confirming_is_left_alone(run, tmp_path):
    shop = Shop(product())

    def ask(_):
        shop.products[1] = shop.products[1].model_copy(update={"yoast": {"seo_title": "Yeni"}})
        return "y"

    fill_seo(
        shop, chain(), Backups(), 1, write=True, ask=ask, console=Console(record=True),
        drafts=DraftStore(tmp_path / "x"), now=lambda: FIXED_NOW,
    )
    assert TITLE not in [m["key"] for m in shop.puts[0][1]] and shop.products[1].yoast["seo_title"] == "Yeni"


def test_verification_mismatch_is_reported(run):
    outcome, log, _ = run(Shop(product(), mangle=lambda value: value + "!"))
    assert outcome is Outcome.MISMATCH and "seo_title" in log


def test_write_reuses_the_saved_draft_without_calling_the_model_again(run):
    writer, shop = Writer(), Shop(product())
    run(shop, write=False, writer=writer)
    _, log, _ = run(shop, writer=writer)
    assert len(writer.meta_prompts) == 1 and "Using saved draft" in log and shop.puts


def test_the_stored_short_description_is_what_must_not_be_copied(run):
    writer = Writer()
    run(Shop(product()), write=False, writer=writer)
    assert "Short description (do not copy): Kısa metin" in writer.meta_prompts[0]


def test_an_unknown_material_still_gets_a_title(run):
    shop = Shop(product(stone_types=["Opal"]))
    outcome, log, _ = run(shop)
    assert outcome is Outcome.WRITTEN and [m["key"] for m in shop.puts[0][1]] == [TITLE, "_eyla_generated"]
    assert "unknown material" in log


def test_an_existing_marker_is_merged_not_replaced(run):
    old = {
        "description": "<p>d</p>", "short_description": "<p>s</p>", "generated_at": "2026-01-01T00:00:00Z",
        "seo_title": "Eski", "fields": {
            "description": {"provider": "groq", "model": "g"},
            "short_description": {"provider": "template", "model": "any-1"},
            "seo_title": {"provider": "code", "model": ""},
        },
    }
    shop = Shop(product(yoast={"seo_title": "Eski"}, marker=json.dumps(old)))
    run(shop)
    marker = marker_of(shop)
    for key in ("description", "short_description", "seo_title", "generated_at"):
        assert marker[key] == old[key]
    assert all(marker["fields"][k] == v for k, v in old["fields"].items())
    assert marker["meta_description"] == GOOD and marker["fields"]["focus_keyphrase"]["provider"] == "code"


def test_a_legacy_marker_keeps_its_providers(run):
    old = {"description": "a", "short_description": "b", "provider": "gemini", "model": "m"}
    shop = Shop(product(marker=json.dumps(old)))
    run(shop)
    edit = analyze_product(shop.products[1])
    assert edit.fields["description"].provider == "gemini"
    assert edit.fields["short_description"].provider == "unknown-legacy"


def test_an_unreadable_marker_is_left_untouched(run):
    shop = Shop(product(marker="not json"))
    _, log, _ = run(shop)
    assert [m["key"] for m in shop.puts[0][1]] == [FOCUSKW, TITLE, METADESC]
    assert shop.products[1].eyla_generated == "not json" and "marker" in log


# --- effects of an SEO-only marker ------------------------------------------------------------------

def test_edits_do_not_count_texts_an_seo_only_marker_never_wrote(run):
    shop = Shop(product())
    run(shop)
    edit = analyze_product(shop.products[1])
    assert set(edit.fields) == {"focus_keyphrase", "seo_title", "meta_description"} and edit.unchanged


def test_edits_command_lists_an_seo_only_product(run, monkeypatch, capsys):
    shop = Shop(product())
    run(shop)

    class Woo:
        @classmethod
        def from_env(cls):
            return cls()

        def __enter__(self):
            return shop

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(eyla, "WooClient", Woo)
    eyla._edits([])
    assert "Ürün 1" in capsys.readouterr().out


def test_autofill_still_fills_a_draft_that_only_got_seo_and_keeps_its_entries():
    marker = {
        "seo_title": "T", "fields": {"seo_title": {"provider": "code", "model": ""}},
        "generated_at": "2026-01-01T00:00:00Z",
    }
    listed = make_product(
        1, meta_keys=["_eyla_generated"], eyla_generated=json.dumps(marker), yoast={"seo_title": "T"}
    )
    assert ineligible_reason(listed) is None
    client = FakeClient([listed])
    result = run_autofill(
        client, generator(), NullStore(), write=True, limit=1, console=Console(record=True),
        missing_fields=lambda p: [], now=lambda: FIXED_NOW,
    )
    assert result.written == 1
    written = json.loads(client.writes[0][3][-1]["value"])
    assert written["seo_title"] == "T" and written["description"]


@pytest.mark.parametrize("raw", ['{"description": "a"}', "not json", None])
def test_autofill_still_skips_texts_already_generated_or_unreadable_markers(raw):
    p = make_product(1, meta_keys=["_eyla_generated"], eyla_generated=raw)
    assert ineligible_reason(p) == "already generated by eyla"


# --- --all-missing -------------------------------------------------------------------------------

FULL = {"focus_keyphrase": "a", "seo_title": "b", "meta_description": "c"}


def run_all(shop, tmp_path, *, limit=5, write=True, answer="y"):
    console = Console(record=True, width=200)
    result = fill_all_missing(
        shop, chain(), Backups(), limit=limit, write=write, ask=lambda _: answer, console=console,
        drafts=DraftStore(tmp_path / "all"), now=lambda: FIXED_NOW,
    )
    return result, console.export_text()


def test_all_missing_lists_published_and_drafts_with_an_empty_field(tmp_path):
    shop = Shop(
        product(1), product(2, status="draft", yoast={"seo_title": "x"}), product(3, yoast=FULL),
        product(4, status="private"),
    )
    result, log = run_all(shop, tmp_path, write=False)
    assert "Ürün 1" in log and "Ürün 2" in log and "Ürün 3" not in log and "Ürün 4" not in log
    assert result.processed == 2 and shop.puts == []


def test_limit_counts_only_products_with_something_to_write(tmp_path):
    # no product type for this category, and the title is already set: nothing can be filled
    stuck = product(1, categories=["Bileklik"], yoast={"seo_title": "x"})
    shop = Shop(stuck, product(2), product(3), product(4))
    result, _ = run_all(shop, tmp_path, limit=2)
    assert [pid for pid, _ in shop.puts] == [2, 3] and result.processed == 2


def test_default_limit_is_five(tmp_path, monkeypatch):
    shop = Shop(*(product(i) for i in range(1, 9)))
    result, _ = run_all(shop, tmp_path)
    assert result.processed == 5 and len(shop.puts) == 5


def test_an_error_on_one_product_does_not_stop_the_others(tmp_path):
    from eyla.woo_client import WooError

    class Flaky(Shop):
        def update_meta(self, product_id, meta_data):
            if product_id == 1:
                raise WooError("HTTP 500")
            super().update_meta(product_id, meta_data)

    result, log = run_all(Flaky(product(1), product(2)), tmp_path)
    assert result.errors == 1 and "HTTP 500" in log and result.processed == 1


# --- CLI ----------------------------------------------------------------------------------------

@pytest.fixture
def cli(monkeypatch, tmp_path):
    shop = Shop(*(product(i, categories=["Bileklik"]) for i in range(1, 8)))

    class Woo:
        @classmethod
        def from_env(cls):
            return cls()

        def __enter__(self):
            return shop

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(eyla, "WooClient", Woo)
    monkeypatch.setattr(eyla, "BACKUP_DB", tmp_path / "data" / "b.sqlite")
    monkeypatch.setattr(eyla, "PROVIDERS", {"gemini": lambda: Writer()})
    monkeypatch.setattr("builtins.input", lambda _: "y")
    return shop


def main(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["eyla", "seo", *args])
    eyla.main()


def test_cli_is_a_dry_run_by_default(cli, monkeypatch, capsys):
    main(monkeypatch, "1")
    assert cli.puts == [] and "Dry run" in capsys.readouterr().out


def test_cli_write(cli, monkeypatch):
    main(monkeypatch, "1", "--write")
    assert [pid for pid, _ in cli.puts] == [1]


@pytest.mark.parametrize(("args", "written"), [((), 5), (("--limit", "2"), 2)])
def test_cli_all_missing_respects_the_limit(cli, monkeypatch, args, written):
    main(monkeypatch, "--all-missing", "--write", *args)
    assert len(cli.puts) == written


@pytest.mark.parametrize(
    "args", [[], ["x"], ["1", "2"], ["1", "--all-missing"], ["1", "--limit", "2"], ["--all-missing", "--limit", "0"],
             ["1", "--wirte"]],
)
def test_cli_usage_errors(cli, monkeypatch, args):
    with pytest.raises(SystemExit) as e:
        main(monkeypatch, *args)
    assert e.value.code == 2 and cli.puts == []


def test_woo_update_meta_sends_only_meta_data():
    import httpx

    from eyla.woo_client import WooClient

    seen = []

    def handler(request):
        seen.append((request.method, request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={})

    client = WooClient("https://shop.example", "u", "p")
    client._http = httpx.Client(base_url="https://shop.example", transport=httpx.MockTransport(handler))
    client.update_meta(5, [{"key": "k", "value": "v"}])
    assert seen == [("PUT", "/wp-json/wc/v3/products/5", {"meta_data": [{"key": "k", "value": "v"}]})]
