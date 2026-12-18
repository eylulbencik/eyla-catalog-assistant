import json
import re
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from rich.console import Console

import eyla
from fake_tags import FakeTagCatalogue
from eyla.autofill import MARKER_KEY, run_autofill
from eyla.fallback import FallbackGenerator
from eyla.generator import FakeIntroWriter, SuggestionGenerator
from eyla.models import Product
from eyla.retry import WriterError
from eyla.seo import YOAST_KEYS
from eyla.woo_client import WooClient, WooError

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
FIXED_NOW = datetime(2026, 12, 13, 9, 30, 5, tzinfo=UTC)


def make_product(pid=1, status="draft", description="", short="", meta_keys=(), **kw) -> Product:
    return Product(
        id=pid, name=f"Product {pid}", status=status, price=None, categories=["Bileklik"],
        necklace_lengths=[], image_urls=[],
        description=description, short_description=short, meta_keys=list(meta_keys),
        **{"bracelet_sizes": ["17 cm"], "stone_types": ["Tatlı Su İncisi"], "clasp_types": [], "extension_chain": [], **kw},
    )


class FakeClient:
    """No network. list_draft_products returns exactly what it was given, even non-drafts."""

    def __init__(self, products, fail_on=()):
        self.products = {p.id: p for p in products}
        self.fail_on = set(fail_on)
        self.writes: list[tuple[int, str, str, list[dict]]] = []
        self.catalogue = FakeTagCatalogue()
        self.find_tag, self.create_tag = self.catalogue.find_tag, self.catalogue.create_tag

    def list_draft_products(self):
        return list(self.products.values())

    def get_product(self, product_id):
        return self.products[product_id]

    def update_content(self, product_id, description, short_description, meta_data, tag_ids=None):
        if product_id in self.fail_on:
            raise WooError("HTTP 500 while writing texts")
        self.writes.append((product_id, description, short_description, meta_data))
        names = {key: name for name, key in YOAST_KEYS.items()}
        self.products[product_id] = self.products[product_id].model_copy(update={
            "description": description, "short_description": short_description,
            "yoast": {names[m["key"]]: m["value"] for m in meta_data if m["key"] in names},
            "tags": self.catalogue.names(tag_ids) or self.products[product_id].tags,
        })


class BannedWriter(FakeIntroWriter):
    def write_intro(self, product, prompt):
        return "Eşsiz zarafet taşıyan bir tasarım."


class DownWriter(FakeIntroWriter):
    def write_intro(self, product, prompt):
        raise WriterError("provider down")


class NamedWriter(FakeIntroWriter):
    model = "test-model"


def generator(writer=None) -> FallbackGenerator:
    suggestion = SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json",
        writer or NamedWriter(), CONFIG_DIR / "examples.json",
    )
    return FallbackGenerator([("fake", suggestion)])


class NullStore:
    def save(self, product_id, fields):
        pass


def run(client, *, write=True, limit=10, writer=None, missing=lambda p: [], product_id=None):
    console = Console(record=True, width=200)
    result = run_autofill(
        client, generator(writer), NullStore(), write=write, limit=limit, console=console,
        missing_fields=missing, now=lambda: FIXED_NOW, product_id=product_id,
    )
    return result, console.export_text()


def test_published_product_is_untouched():
    client = FakeClient([make_product(1, status="publish")])
    result, _ = run(client)
    assert client.writes == [] and result.written == 0
    assert result.attempted == 0


@pytest.mark.parametrize("fields", [{"description": "<p>Mine</p>"}, {"short": "Mine"}], ids=["description", "short"])
def test_draft_with_existing_text_is_untouched(fields):
    client = FakeClient([make_product(1, **fields)])
    run(client)
    assert client.writes == []


def test_product_already_marked_is_skipped():
    client = FakeClient([make_product(1, meta_keys=["other", MARKER_KEY])])
    run(client)
    assert client.writes == []


def test_banned_text_is_skipped_and_logged():
    client = FakeClient([make_product(1)])
    result, log = run(client, writer=BannedWriter())
    assert client.writes == []
    assert result.skipped["banned phrases"] == 1 and result.errors == 0
    assert "eşsiz zarafet" in log and "Skipped" in log


def test_missing_attributes_skip_before_generating():
    client = FakeClient([make_product(1)])
    result, log = run(client, writer=DownWriter(), missing=lambda p: ["metal", "clasp type"])
    assert client.writes == []
    assert result.skipped["missing attributes"] == 1 and result.errors == 0
    assert "metal, clasp type" in log


def test_limit_is_respected_after_filtering():
    products = [make_product(1, description="x"), *(make_product(i) for i in range(2, 8))]
    client = FakeClient(products)
    result, _ = run(client, limit=3)
    assert [w[0] for w in client.writes] == [2, 3, 4]
    assert result.attempted == 3


def test_skipped_products_do_not_use_up_the_limit():
    client = FakeClient([make_product(i) for i in range(1, 7)])
    result, _ = run(client, limit=2, missing=lambda p: ["metal"] if p.id <= 3 else [])
    assert [w[0] for w in client.writes] == [4, 5]
    assert result.skipped["missing attributes"] == 3 and result.written == 2


def test_banned_skips_do_not_use_up_the_limit_either():
    class BannedForOdd(FakeIntroWriter):
        def write_intro(self, product, prompt):
            return "Eşsiz zarafet." if product.id % 2 else "Sade bir tasarım."

    client = FakeClient([make_product(i) for i in range(1, 7)])
    run(client, limit=2, writer=BannedForOdd())
    assert [w[0] for w in client.writes] == [2, 4]


def test_dry_run_limit_counts_what_would_be_written():
    client = FakeClient([make_product(i) for i in range(1, 6)])
    result, log = run(client, write=False, limit=2, missing=lambda p: ["metal"] if p.id == 1 else [])
    assert result.written == 2 and client.writes == []
    assert "Would write: 2 " in log and "Would write: 3 " in log and "Would write: 4 " not in log


def test_products_are_processed_in_ascending_id_order_whatever_the_api_returns():
    client = FakeClient([make_product(i) for i in (9, 3, 7, 1)])
    run(client, limit=3)
    assert [w[0] for w in client.writes] == [1, 3, 7]


def test_id_processes_only_that_product():
    client = FakeClient([make_product(i) for i in (1, 2, 3)])
    result, _ = run(client, product_id=2)
    assert [w[0] for w in client.writes] == [2] and result.attempted == 1


@pytest.mark.parametrize(
    "product",
    [
        make_product(2, status="publish"),
        make_product(2, description="<p>Mine</p>"),
        make_product(2, short="Mine"),
        make_product(2, meta_keys=[MARKER_KEY]),
    ],
    ids=["published", "description", "short", "marked"],
)
def test_id_still_applies_the_eligibility_rules(product):
    client = FakeClient([product])
    result, log = run(client, product_id=2)
    assert client.writes == [] and result.attempted == 0 and "Skipped" in log


def test_id_still_applies_the_attribute_and_banned_guards():
    client = FakeClient([make_product(2)])
    run(client, product_id=2, missing=lambda p: ["metal"])
    run(client, product_id=2, writer=BannedWriter())
    assert client.writes == []


def test_meta_data_is_written_with_the_texts_in_one_call():
    client = FakeClient([make_product(5)])
    result, log = run(client)
    assert len(client.writes) == 1
    pid, description, short, meta = client.writes[0]
    assert pid == 5 and description.startswith("<p>") and short.startswith("<p>")
    assert [m["key"] for m in meta] == ["_yoast_wpseo_title", MARKER_KEY]
    marker = json.loads(meta[-1]["value"])
    template_id = marker["fields"]["short_description"]["model"]
    assert re.fullmatch(r"(any|pearl)-\d+", template_id)
    assert marker == {
        "description": description, "short_description": short, "generated_at": "2026-12-13T09:30:05Z",
        "seo_title": "Product 5 | Eyla", "tags": "tatlı su incisi, inci",
        "fields": {
            "description": {"provider": "fake", "model": "test-model"},
            "short_description": {"provider": "template-fallback", "model": template_id},
            "seo_title": {"provider": "code", "model": ""},
            "tags": {"provider": "code", "model": ""},
        },
    }
    assert result.written == 1 and "Written 1 / skipped 0 / errors 0" in log


def test_dry_run_writes_nothing_but_shows_the_texts():
    client = FakeClient([make_product(1)])
    result, log = run(client, write=False)
    assert client.writes == []
    assert result.written == 1
    assert "Would write" in log and "Dry run: would write 1 / skipped 0 / errors 0" in log


def test_product_edited_during_generation_is_not_overwritten():
    client = FakeClient([make_product(1)])
    listed = client.products[1]
    client.list_draft_products = lambda: [listed]
    client.products[1] = make_product(1, description="<p>Typed meanwhile</p>")
    result, _ = run(client)
    assert client.writes == [] and result.skipped["changed in store"] == 1


def test_one_failing_write_does_not_stop_the_run():
    client = FakeClient([make_product(1), make_product(2)], fail_on=[1])
    result, log = run(client)
    assert [w[0] for w in client.writes] == [2]
    assert (result.written, result.errors) == (1, 1) and not result.all_failed
    assert "HTTP 500" in log


def test_exit_state_is_failed_only_when_every_attempt_errored():
    result, _ = run(FakeClient([make_product(1), make_product(2)]), writer=DownWriter())
    assert result.errors == 2 and result.all_failed
    result, _ = run(FakeClient([]))
    assert not result.all_failed  # nothing attempted is not a failure


# --- CLI ---------------------------------------------------------------------------------------

class _Ctx(FakeClient):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def cli_client(monkeypatch, tmp_path):
    full = dict(stone_types=["Ametist"], stone_size=["8 mm"], metal=["Çelik"], clasp_types=["Kanca"], extension_chain=["Var"])
    client = _Ctx([make_product(1, **full), make_product(2, **full)])
    monkeypatch.setattr(eyla, "WooClient", type("Woo", (), {"from_env": classmethod(lambda cls: client)}))
    monkeypatch.setattr(eyla, "_build_generator", lambda console, provider: generator())
    monkeypatch.setattr(eyla, "BACKUP_DB", tmp_path / "data" / "b.sqlite")
    return client


def test_cli_defaults_to_dry_run(cli_client, capsys):
    eyla._autofill([])
    assert cli_client.writes == []
    assert "Dry run: would write 2" in capsys.readouterr().out


def test_cli_write_flag_writes_and_limit_caps(cli_client):
    eyla._autofill(["--write", "--limit", "1"])
    assert [w[0] for w in cli_client.writes] == [1]


@pytest.mark.parametrize("args", [["--limit", "0"], ["--limit", "x"], ["--write", "--dry-run"], ["--bogus"]])
def test_cli_rejects_bad_arguments(cli_client, args):
    with pytest.raises(SystemExit) as exit_info:
        eyla._autofill(args)
    assert exit_info.value.code == 2 and cli_client.writes == []


def test_cli_exits_1_when_every_product_errored(monkeypatch, cli_client):
    monkeypatch.setattr(eyla, "_build_generator", lambda console, provider: generator(DownWriter()))
    with pytest.raises(SystemExit) as exit_info:
        eyla._autofill(["--write"])
    assert exit_info.value.code == 1


# --- WooClient ---------------------------------------------------------------------------------

def woo_with(handler) -> WooClient:
    client = WooClient("https://shop.example", "u", "p")
    client._http = httpx.Client(base_url="https://shop.example", transport=httpx.MockTransport(handler))
    return client


def api_item(pid):
    return {"id": pid, "name": f"P{pid}", "status": "draft", "meta_data": [{"id": 1, "key": "_x", "value": "1"}]}


def test_list_draft_products_filters_by_status_and_follows_pagination():
    seen = []

    def handler(request):
        seen.append(dict(request.url.params))
        page = int(request.url.params["page"])
        return httpx.Response(200, json=[api_item(page)], headers={"X-WP-TotalPages": "3"})

    products = woo_with(handler).list_draft_products()
    assert [p.id for p in products] == [1, 2, 3]
    assert all(params["status"] == "draft" for params in seen)
    assert products[0].meta_keys == ["_x"]


def test_update_content_sends_one_put_with_only_the_three_fields():
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(200, json={})

    meta = [{"key": MARKER_KEY, "value": "{}"}]
    woo_with(handler).update_content(9, "<p>d</p>", "<p>s</p>", meta)
    assert len(requests) == 1 and requests[0].method == "PUT"
    assert requests[0].url.path == "/wp-json/wc/v3/products/9"
    assert json.loads(requests[0].content) == {
        "description": "<p>d</p>", "short_description": "<p>s</p>", "meta_data": meta,
    }


def test_cli_id_flag(cli_client):
    eyla._autofill(["--write", "--id", "2"])
    assert [w[0] for w in cli_client.writes] == [2]


def test_cli_rejects_bad_id(cli_client):
    with pytest.raises(SystemExit) as exit_info:
        eyla._autofill(["--id", "abc"])
    assert exit_info.value.code == 2


def test_unsupported_material_is_skipped_with_a_reason_and_no_llm_call():
    class CountingWriter(NamedWriter):
        calls = 0

        def write_intro(self, product, prompt):
            type(self).calls += 1
            return super().write_intro(product, prompt)

    client = FakeClient([make_product(1, stone_types=["Opal"])])
    result, log = run(client, writer=CountingWriter())
    assert client.writes == [] and CountingWriter.calls == 0
    assert result.skipped["unsupported product"] == 1 and result.errors == 0
    assert 'unknown material "Opal"' in log
