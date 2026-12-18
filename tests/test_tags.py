"""Product tags: built by code, written only when the product has none, created only in write mode."""

import json

import httpx
import pytest
from fake_tags import FakeTagCatalogue
from rich.console import Console
from test_autofill import FIXED_NOW, CONFIG_DIR, FakeClient, NullStore, generator, make_product
from test_apply import RecordingStore

from eyla.apply import Outcome, apply_description, mismatched_fields
from eyla.backup import backup_fields
from eyla.generator import FakeIntroWriter, SuggestionGenerator
from eyla.autofill import run_autofill
from eyla.models import Product
from eyla.woo_client import WooClient, WooError


def product_1(**kw):
    return make_product(1).model_copy(update={"categories": ["İnci Bileklik"], **kw})


def tags_for(**kw) -> list[str]:
    product = product_1(**{"stone_types": [], **kw})
    suggestion = SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", FakeIntroWriter(),
        CONFIG_DIR / "examples.json",
    )
    return suggestion.build_tags(product)


# --- building ----------------------------------------------------------------------------------

def test_turkish_lowercasing_of_dotted_and_dotless_i():
    tags = tags_for(stone_types=["İRİ Kuvars", "Pembe Kuvars"], metal=["Işıltılı Çelik"])
    assert "iri kuvars" in tags and "pembe kuvars" in tags and "ışıltılı çelik" in tags


def test_pearl_adds_inci_after_the_materials():
    assert tags_for(stone_types=["Tatlı Su İncisi"]) == ["tatlı su incisi", "inci", "bileklik"]


def test_stone_only_product_gets_no_inci():
    assert tags_for(stone_types=["Hematit"]) == ["hematit", "bileklik"]


def test_mixed_product_follows_the_fixed_order():
    tags = tags_for(
        categories=["İnci Set"], stone_types=["Hematit", "Tatlı Su İncisi"],
        name="Barok Oval İnci Set", metal=["Altın Kaplama", "Paslanmaz Çelik"],
    )
    assert tags == [
        "hematit", "tatlı su incisi", "inci", "set", "barok", "oval", "altın kaplama", "paslanmaz çelik",
    ]


def test_duplicates_are_removed_whatever_the_case():
    assert tags_for(stone_types=["Hematit", "HEMATİT"], name="Barok BAROK Bileklik") == [
        "hematit", "bileklik", "barok",
    ]


def test_at_most_eight_tags_keeping_the_first_ones():
    stones = [f"Taş{i}" for i in range(6)]
    tags = tags_for(stone_types=stones, name="Barok Oval Bileklik", metal=["Altın Kaplama"])
    assert len(tags) == 8 and tags[:6] == [s.lower() for s in stones] and tags[6] == "bileklik"


def test_no_type_tag_without_a_mapped_category():
    assert tags_for(categories=["Bilinmeyen"], stone_types=["Hematit"]) == ["hematit"]


def test_nothing_fixed_is_added_to_an_empty_product():
    assert tags_for() == ["bileklik"]


def test_product_that_already_has_tags_gets_none():
    assert tags_for(stone_types=["Hematit"], tags=["eski"]) == []


# --- writing -----------------------------------------------------------------------------------

def autofill(client, *, write):
    console = Console(record=True, width=200)
    result = run_autofill(
        client, generator(), NullStore(), write=write, limit=10, console=console,
        missing_fields=lambda p: [], now=lambda: FIXED_NOW,
    )
    return result, console.export_text()


def test_dry_run_creates_and_looks_up_nothing_and_shows_the_tags():
    client = FakeClient([product_1()])
    _, log = autofill(client, write=False)
    assert "Tags: tatlı su incisi, inci, bileklik" in log
    assert client.catalogue.created == [] and client.catalogue.lookups == [] and client.writes == []


def test_write_reuses_existing_tags_and_creates_only_missing_ones():
    client = FakeClient([product_1()])
    client.catalogue = FakeTagCatalogue({"İnci": 7})
    client.find_tag, client.create_tag = client.catalogue.find_tag, client.catalogue.create_tag
    autofill(client, write=True)
    assert client.catalogue.created == ["tatlı su incisi", "bileklik"]
    assert client.products[1].tags == ["tatlı su incisi", "İnci", "bileklik"]


def test_write_records_tags_in_the_marker_with_provider_code():
    client = FakeClient([product_1()])
    autofill(client, write=True)
    marker = json.loads(client.writes[0][3][-1]["value"])
    assert marker["fields"]["tags"] == {"provider": "code", "model": ""}
    assert marker["tags"] == "tatlı su incisi, inci, bileklik"


def test_existing_tags_are_never_modified():
    client = FakeClient([product_1(tags=["Elle Eklenen"])])
    autofill(client, write=True)
    assert client.catalogue.created == [] and client.catalogue.lookups == []
    assert client.products[1].tags == ["Elle Eklenen"]
    assert "tags" not in json.loads(client.writes[0][3][-1]["value"])["fields"]


def test_tags_set_in_the_store_while_generating_are_not_overwritten():
    listed = product_1()
    client = FakeClient([listed])
    client.get_product = lambda pid: listed.model_copy(update={"tags": ["Elle Eklenen"]})
    _, log = autofill(client, write=True)
    assert client.catalogue.created == [] and client.catalogue.lookups == [] and len(client.writes) == 1
    assert "tags: skipped: already has tags" in log


def test_existing_tags_are_backed_up_before_a_write():
    saved = []

    class Store:
        def save(self, product_id, fields):
            saved.append(fields)

    client = FakeClient([product_1()])
    run_autofill(
        client, generator(), Store(), write=True, limit=10, console=Console(record=True),
        missing_fields=lambda p: [], now=lambda: FIXED_NOW,
    )
    assert saved[0]["tags"] == "[]"
    assert "tags" in backup_fields(product_1(tags=["a"])) and backup_fields(product_1(tags=["a"]))["tags"] == '["a"]'


def test_apply_dry_run_shows_tags_and_creates_nothing():
    client = FakeClientForApply()
    console = Console(record=True, width=200)
    outcome = apply_description(
        client, generator(), RecordingStore([]), 7, write=False, ask=lambda _: "y", console=console,
    )
    assert outcome is Outcome.DRY_RUN
    assert "Tags: tatlı su incisi, inci" in console.export_text()
    assert client.catalogue.created == [] and client.catalogue.lookups == []


def FakeClientForApply():
    from test_apply import FakeClient as ApplyClient

    return ApplyClient([])


def test_apply_write_creates_tags_and_verifies_them():
    client = FakeClientForApply()
    console = Console(record=True, width=200)
    outcome = apply_description(
        client, generator(), RecordingStore([]), 7, write=True, ask=lambda _: "y", console=console,
        now=lambda: FIXED_NOW,
    )
    assert outcome is Outcome.WRITTEN
    assert client.catalogue.created == ["tatlı su incisi", "inci"] and client.stored_tags == ["tatlı su incisi", "inci"]


def test_verification_reports_tags_the_store_did_not_keep():
    fetched = product_1(tags=["inci"])
    assert mismatched_fields({"tags": "tatlı su incisi, inci"}, fetched) == {"tags": "inci"}
    assert mismatched_fields({"tags": "inci, tatlı su incisi"}, product_1(tags=["Tatlı Su İncisi", "İnci"])) == {}


# --- WooClient ---------------------------------------------------------------------------------

def woo_with(handler) -> WooClient:
    client = WooClient("https://shop.example", "u", "p")
    client._http = httpx.Client(base_url="https://shop.example", transport=httpx.MockTransport(handler))
    return client


def test_find_tag_matches_exactly_and_case_insensitively():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=[{"id": 3, "name": "İnci Kolye"}, {"id": 4, "name": "İnci"}])

    assert woo_with(handler).find_tag("inci") == 4
    assert seen[0].method == "GET" and seen[0].url.path == "/wp-json/wc/v3/products/tags"
    assert seen[0].url.params["search"] == "inci"


def test_find_tag_returns_none_when_missing():
    assert woo_with(lambda r: httpx.Response(200, json=[{"id": 3, "name": "inci kolye"}])).find_tag("inci") is None


def test_create_tag_posts_the_name():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(201, json={"id": 12, "name": "barok"})

    assert woo_with(handler).create_tag("barok") == 12
    assert seen[0].method == "POST" and json.loads(seen[0].content) == {"name": "barok"}


def test_create_tag_uses_the_id_of_a_tag_created_in_the_meantime():
    body = {"code": "term_exists", "data": {"resource_id": 55}}
    assert woo_with(lambda r: httpx.Response(400, json=body)).create_tag("barok") == 55


def test_create_tag_failure_is_a_woo_error():
    with pytest.raises(WooError, match="HTTP 500"):
        woo_with(lambda r: httpx.Response(500)).create_tag("barok")


def test_create_tag_timeout_is_a_woo_error():
    def handler(request):
        raise httpx.ReadTimeout("slow")

    with pytest.raises(WooError, match="no response within"):
        woo_with(handler).create_tag("barok")


def test_update_content_sends_tag_ids_only_when_given():
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={})

    client = woo_with(handler)
    client.update_content(9, "d", "s", [], [3, 4])
    client.update_content(9, "d", "s", [])
    assert bodies[0]["tags"] == [{"id": 3}, {"id": 4}] and "tags" not in bodies[1]


@pytest.mark.parametrize("name", ["Barok Uçlu Tatlı Su İncisi Kolye", "barok uç Tatlı Su İncisi Kolye"])
def test_pendant_shape_is_stated_in_the_prompt_and_still_tagged(name):
    suggestion = SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", FakeIntroWriter(),
        CONFIG_DIR / "examples.json",
    )
    product = product_1(name=name)
    prompt = suggestion.build_prompt(product)
    assert "Only the pendant is a barok pearl; the other pearls are not barok." in prompt
    assert "pearl shape (from the name)" not in prompt
    assert "barok" in suggestion.build_tags(product)


def test_pearl_shape_comes_only_from_the_name_and_reaches_the_prompt():
    suggestion = SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", FakeIntroWriter(),
        CONFIG_DIR / "examples.json",
    )
    pearl = product_1(name="BAROK İnci Bileklik")
    assert "- pearl shape (from the name): barok" in suggestion.build_prompt(pearl)
    assert "pearl shape (from the name)" not in suggestion.build_prompt(product_1(name="İnci Bileklik"))
    stone = product_1(name="Barok Ametist Bileklik", stone_types=["Ametist"])
    assert "pearl shape (from the name)" not in suggestion.build_prompt(stone)
    assert "barok" not in suggestion.build_tags(stone.model_copy(update={"name": "Ametist Bileklik"}))
