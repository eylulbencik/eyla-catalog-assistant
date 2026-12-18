"""Yoast SEO fields: focus keyphrase and title from code, meta description from the writer."""

import json
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pytest
from rich.console import Console

from fake_tags import FakeTagCatalogue
from eyla.apply import Outcome, apply_description
from eyla.autofill import run_autofill
from eyla.backup import BackupStore, backup_fields
from eyla.edits import analyze_product, csv_row, summarize, summarize_by_field_provider
from eyla.generator import SuggestionGenerator
from eyla.models import Product
from eyla.seo import YOAST_KEYS

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
FOCUSKW, TITLE, METADESC = "_yoast_wpseo_focuskw", "_yoast_wpseo_title", "_yoast_wpseo_metadesc"

GOOD = (
    "Elde dizilen hematit bileklik, sade çizgisiyle günlük kombinlerinize kolayca uyum sağlayan, "
    "her gün severek kullanacağınız rahat bir parça."
)


def make_product(**kw) -> Product:
    base = dict(
        id=1, name="Gece Bileklik", status="draft", price=None, categories=["İnci Bileklik"],
        stone_types=["Hematit"], bracelet_sizes=["17 cm"], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    return Product(**{**base, **kw})


class Writer:
    """Fake provider: a fixed intro, and scripted meta descriptions (the last one repeats)."""

    model = "test-model"

    def __init__(self, *metas: str) -> None:
        self.metas = list(metas) or [GOOD]
        self.meta_prompts: list[str] = []

    def write_intro(self, product, prompt):
        if not prompt.startswith("Write the meta description"):
            return "Sade bir tasarım."
        self.meta_prompts.append(prompt)
        return self.metas.pop(0) if len(self.metas) > 1 else self.metas[0]


def make_generator(writer=None) -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", writer or Writer(),
    )


# --- product model -----------------------------------------------------------------------------

def test_product_reads_only_the_three_yoast_keys():
    product = Product.from_api({
        "id": 1, "name": "P", "status": "draft",
        "meta_data": [
            {"key": FOCUSKW, "value": "kw"}, {"key": TITLE, "value": ""},
            {"key": "_yoast_wpseo_linkdex", "value": "50"},
        ],
    })
    assert product.yoast == {"focus_keyphrase": "kw"}
    assert list(YOAST_KEYS.values()) == [FOCUSKW, TITLE, METADESC]


# --- focus keyphrase and title -----------------------------------------------------------------

@pytest.mark.parametrize(
    ("stones", "category", "expected"),
    [
        (["Hematit"], "İnci Bileklik", "hematit bileklik"),
        (["Tatlı Su İncisi"], "İnci Kolye", "tatlı su incisi kolye"),
        (["Pembe Kuvars"], "İnci Set", "pembe kuvars set"),
        (["Ametist", "Tatlı Su İncisi"], "İnci Kolye", "tatlı su incisi kolye"),
        (["Sitrin", "Ametist"], "İnci Bileklik", "sitrin bileklik"),
        (["HEMATİT"], "İNCİ BİLEKLİK", "hematit bileklik"),
    ],
)
def test_focus_keyphrase(stones, category, expected):
    assert make_generator().focus_keyphrase(make_product(stone_types=stones, categories=[category])) == expected


def test_a_set_category_wins_over_its_parts():
    product = make_product(categories=["İnci Bileklik", "İnci Set"])
    assert make_generator().focus_keyphrase(product) == "hematit set"


def test_turkish_lowercase():
    from eyla.short_description import lower_tr

    assert lower_tr("İNCİ IŞIK") == "inci ışık"


def test_unmapped_category_has_no_keyphrase_and_warns_but_keeps_the_title():
    writer = Writer()
    draft = make_generator(writer).generate(make_product(categories=["Bileklik"]))
    assert list(draft.seo) == ["seo_title"]
    assert writer.meta_prompts == []
    assert any("focus keyphrase" in w and "Bileklik" in w for w in draft.seo_warnings)


def test_short_title_keeps_the_name_as_is():
    assert make_generator().seo_title(make_product(name="TEST - Gece Bileklik")) == "TEST - Gece Bileklik | Eyla"


def test_long_title_is_cut_at_a_word_boundary_without_ellipsis():
    name = "Gerçek Tatlı Su İncisi ve Hematit Taşlı Zarif Günlük Bileklik Modeli"
    title = make_generator().seo_title(make_product(name=name))
    assert title == "Gerçek Tatlı Su İncisi ve Hematit Taşlı Zarif Günlük | Eyla"
    assert len(title) <= 60 and "…" not in title and "..." not in title


def test_title_of_exactly_60_is_not_cut():
    name = "a" * 40 + " " + "b" * 12
    assert make_generator().seo_title(make_product(name=name)) == f"{name} | Eyla"


def test_title_with_one_huge_word_is_hard_cut():
    assert make_generator().seo_title(make_product(name="x" * 80)) == "x" * 53 + " | Eyla"


def test_title_unescapes_entities_and_does_not_end_on_a_separator():
    generator = make_generator()
    assert generator.seo_title(make_product(name="Kolye &amp; Bileklik")) == "Kolye & Bileklik | Eyla"
    name = "a" * 50 + " & Bileklik"
    assert generator.seo_title(make_product(name=name)) == "a" * 50 + " | Eyla"


# --- meta description validator ----------------------------------------------------------------

def problems(text, *, short="Hematit taşlarından oluşan bileklik, sade ve zarif bir görünüm sunar.", **kw):
    return make_generator().metadesc_problems(make_product(**kw), text, "hematit bileklik", short)


def padded(start: str, length: int) -> str:
    return (start + " " + "a " * 100)[: length - 1] + "."


def test_good_meta_description_has_no_problems():
    assert 120 <= len(GOOD) <= 155
    assert problems(GOOD) == []


@pytest.mark.parametrize(("length", "ok"), [(119, False), (120, True), (155, True), (156, False)])
def test_meta_description_length(length, ok):
    text = padded("Hematit bileklik", length)
    assert len(text) == length
    assert (problems(text) == []) is ok


@pytest.mark.parametrize(
    "text",
    [
        GOOD.replace("hematit bileklik", "zarif bileklik"),
        GOOD.replace("rahat bir parça", "hematit bileklik"),
        GOOD.replace("hematit bileklik", "hematit bileklikler"),
    ],
    ids=["missing", "twice", "suffixed"],
)
def test_keyphrase_must_appear_exactly_once(text):
    assert any("exactly once" in p for p in problems(text))


def test_keyphrase_match_uses_turkish_case_folding():
    assert problems(GOOD.replace("hematit bileklik", "HEMATİT BİLEKLİK")) == []


@pytest.mark.parametrize("mark", ["✨", "🐚", "#takı"])
def test_emoji_and_hashtags_are_rejected(mark):
    assert problems(GOOD[:-1] + f" {mark}")


@pytest.mark.parametrize(
    ("replacement", "expected"),
    [
        ("göz alıcı", "göz alıcı"),
        ("usta elinden", "usta"),
        ("taşları tasarladığımız", "taşları tasarladığımız"),
        ("doğal hematit", "forbidden wording: doğal hematit"),
        ("inci gibi", "forbidden wording: inci"),
    ],
)
def test_banned_false_craft_and_wording_are_rejected(replacement, expected):
    assert expected in problems(GOOD.replace("kolayca uyum", replacement))


def test_copying_the_short_description_is_rejected():
    short = "Elde dizilen hematit bileklik, sade çizgisiyle günlük kombinlerinize kolayca uyum sağlayan bir parça."
    assert any("short description" in p for p in problems(GOOD, short=short))


# --- generation --------------------------------------------------------------------------------

def test_draft_holds_all_three_fields():
    writer = Writer(f'"{GOOD}"')
    draft = make_generator(writer).generate(make_product())
    assert draft.seo == {
        "focus_keyphrase": "hematit bileklik", "seo_title": "Gece Bileklik | Eyla", "meta_description": GOOD,
    }
    assert draft.seo_already_set == [] and draft.seo_warnings == []
    assert "hematit bileklik" in writer.meta_prompts[0]
    assert "İnciler ve doğal taşlar hazır olarak temin edilir" in writer.meta_prompts[0]


def test_invalid_meta_description_is_regenerated_and_told_why():
    writer = Writer("kısa", GOOD)
    draft = make_generator(writer).generate(make_product())
    assert draft.seo["meta_description"] == GOOD
    assert len(writer.meta_prompts) == 2 and "rejected" in writer.meta_prompts[1]


def test_still_invalid_after_three_retries_is_left_out_with_a_warning():
    writer = Writer("kısa")
    draft = make_generator(writer).generate(make_product())
    assert len(writer.meta_prompts) == 4
    assert "meta_description" not in draft.seo and set(draft.seo) == {"focus_keyphrase", "seo_title"}
    assert any("meta description" in w for w in draft.seo_warnings)
    assert draft.banned_hits == []  # a bad meta description never blocks the rest


def test_fields_already_set_are_not_generated():
    writer = Writer()
    set_already = {"focus_keyphrase": "benim", "seo_title": "Başlığım", "meta_description": "Açıklamam"}
    draft = make_generator(writer).generate(make_product(yoast=set_already))
    assert draft.seo == {} and writer.meta_prompts == []
    assert draft.seo_already_set == ["focus_keyphrase", "seo_title", "meta_description"]


def test_meta_description_follows_a_keyphrase_already_on_the_product():
    meta = GOOD.replace("hematit bileklik", "siyah taş bileklik")
    writer = Writer(meta)
    draft = make_generator(writer).generate(make_product(yoast={"focus_keyphrase": "siyah taş bileklik"}))
    assert draft.seo["meta_description"] == meta and "focus_keyphrase" not in draft.seo


# --- writing -----------------------------------------------------------------------------------

class Store:
    """Fake store client that applies writes, so the re-fetch sees them."""

    def __init__(self, product: Product, other_meta=(), mangle=None) -> None:
        self.product = product
        self.meta = {"_yoast_wpseo_linkdex": "55", "_yoast_wpseo_content_score": "30", **dict(other_meta)}
        self.puts: list[list[dict]] = []
        self.mangle = mangle or (lambda key, value: value)
        self.catalogue = FakeTagCatalogue()
        self.find_tag, self.create_tag = self.catalogue.find_tag, self.catalogue.create_tag

    def list_draft_products(self):
        return [self.product]

    def get_product(self, product_id):
        return self.product

    def update_content(self, product_id, description, short_description, meta_data, tag_ids=None):
        self.puts.append(meta_data)
        for item in meta_data:
            self.meta[item["key"]] = self.mangle(item["key"], item["value"])
        names = {key: name for name, key in YOAST_KEYS.items()}
        yoast = {**self.product.yoast, **{names[k]: v for k, v in self.meta.items() if k in names}}
        self.product = self.product.model_copy(update={
            "description": description, "short_description": short_description, "yoast": yoast,
            "eyla_generated": self.meta.get("_eyla_generated"), "meta_keys": list(self.meta),
            "tags": self.catalogue.names(tag_ids) or self.product.tags,
        })


class Named:
    """A SuggestionGenerator with the provider and model that FallbackGenerator reports."""

    provider, model = "fake", "test-model"

    def __init__(self, writer=None) -> None:
        self.generate = make_generator(writer).generate


def apply(client, tmp_path, *, write=True, answer="y", writer=None):
    console = Console(record=True, width=200)
    outcome = apply_description(
        client, Named(writer), BackupStore(tmp_path / "b.sqlite"), 1,
        write=write, ask=lambda _: answer, console=console,
    )
    return outcome, console.export_text()


def autofill(client, tmp_path, *, write=True, writer=None):
    console = Console(record=True, width=200)
    result = run_autofill(
        client, Named(writer), BackupStore(tmp_path / "b.sqlite"), write=write, limit=10, console=console,
        missing_fields=lambda p: [], now=lambda: datetime(2026, 12, 16, tzinfo=UTC),
    )
    return result, console.export_text()


def backup_rows(tmp_path) -> dict[str, str]:
    conn = sqlite3.connect(tmp_path / "b.sqlite")
    rows = dict(conn.execute("SELECT field, old_value FROM backups").fetchall())
    conn.close()
    return rows


@pytest.mark.parametrize("run", [apply, autofill], ids=["apply", "autofill"])
def test_write_sends_the_fields_in_one_put_and_leaves_other_yoast_keys(run, tmp_path):
    client = Store(make_product())
    run(client, tmp_path)
    assert len(client.puts) == 1
    assert [m["key"] for m in client.puts[0]] == [FOCUSKW, TITLE, METADESC, "_eyla_generated"]
    assert client.meta[METADESC] == GOOD
    assert client.meta["_yoast_wpseo_linkdex"] == "55" and client.meta["_yoast_wpseo_content_score"] == "30"
    marker = json.loads(client.meta["_eyla_generated"])
    assert marker["focus_keyphrase"] == "hematit bileklik" and marker["meta_description"] == GOOD
    assert marker["fields"]["focus_keyphrase"] == {"provider": "code", "model": ""}
    assert marker["fields"]["seo_title"] == {"provider": "code", "model": ""}
    assert marker["fields"]["meta_description"] == {"provider": "fake", "model": "test-model"}
    assert marker["fields"]["description"] == {"provider": "fake", "model": "test-model"}


@pytest.mark.parametrize("run", [apply, autofill], ids=["apply", "autofill"])
def test_write_fills_only_empty_fields(run, tmp_path):
    client = Store(make_product(yoast={"seo_title": "Başlığım"}), other_meta={TITLE: "Başlığım"})
    _, log = run(client, tmp_path)
    assert TITLE not in [m["key"] for m in client.puts[0]]
    assert client.meta[TITLE] == "Başlığım"
    assert "skipped: already set" in log
    assert "seo_title" not in json.loads(client.meta["_eyla_generated"])["fields"]


@pytest.mark.parametrize("run", [apply, autofill], ids=["apply", "autofill"])
def test_a_field_set_while_generating_is_not_overwritten(run, tmp_path):
    client = Store(make_product())

    class Meanwhile(Writer):
        def write_intro(self, product, prompt):
            client.product = client.product.model_copy(update={"yoast": {"seo_title": "Elle yazdım"}})
            return super().write_intro(product, prompt)

    run(client, tmp_path, writer=Meanwhile())
    assert TITLE not in [m["key"] for m in client.puts[0]]
    assert backup_rows(tmp_path)[TITLE] == "Elle yazdım"


@pytest.mark.parametrize("run", [apply, autofill], ids=["apply", "autofill"])
def test_old_yoast_values_are_backed_up(run, tmp_path):
    client = Store(make_product(yoast={"focus_keyphrase": "benim"}))
    run(client, tmp_path)
    rows = backup_rows(tmp_path)
    assert rows[FOCUSKW] == "benim" and rows[TITLE] == "" and rows[METADESC] == ""
    assert "description" in rows


def test_backup_fields_include_the_yoast_keys():
    fields = backup_fields(make_product(yoast={"meta_description": "eski"}))
    assert (fields[FOCUSKW], fields[TITLE], fields[METADESC]) == ("", "", "eski")


def test_autofill_backup_failure_blocks_the_write():
    class Broken:
        def save(self, product_id, fields):
            raise sqlite3.OperationalError("disk full")

    client = Store(make_product())
    result = run_autofill(
        client, Named(), Broken(), write=True, limit=1, console=Console(record=True),
        missing_fields=lambda p: [],
    )
    assert client.puts == [] and result.errors == 1


@pytest.mark.parametrize("run", [apply, autofill], ids=["apply", "autofill"])
def test_dry_run_previews_the_fields_and_writes_nothing(run, tmp_path):
    client = Store(make_product())
    _, log = run(client, tmp_path, write=False)
    assert client.puts == []
    assert "hematit bileklik" in log and "Gece Bileklik | Eyla" in log and "Elde dizilen" in log


def test_apply_verify_catches_a_yoast_field_that_was_not_stored(tmp_path):
    client = Store(make_product(), mangle=lambda key, value: "" if key == METADESC else value)
    outcome, log = apply(client, tmp_path)
    assert outcome is Outcome.MISMATCH and "meta_description" in log


def test_autofill_verify_catches_a_yoast_field_that_was_not_stored(tmp_path):
    client = Store(make_product(), mangle=lambda key, value: "" if key == TITLE else value)
    result, log = autofill(client, tmp_path)
    assert result.errors == 1 and result.written == 1 and "seo_title" in log


def test_apply_keeps_the_marker_entry_of_a_field_it_skips(tmp_path):
    client = Store(make_product())
    apply(client, tmp_path)
    apply(client, tmp_path)
    marker = json.loads(client.meta["_eyla_generated"])
    assert marker["meta_description"] == GOOD
    assert marker["fields"]["meta_description"] == {"provider": "fake", "model": "test-model"}


def test_warning_is_printed_when_the_meta_description_is_left_out(tmp_path):
    client = Store(make_product())
    _, log = autofill(client, tmp_path, writer=Writer("kısa"))
    assert "Warning" in log and "meta description" in log
    assert METADESC not in client.meta


# --- edits -------------------------------------------------------------------------------------

def test_edits_include_the_yoast_fields(tmp_path):
    client = Store(make_product())
    apply(client, tmp_path)
    edited = client.product.model_copy(update={"yoast": {**client.product.yoast, "seo_title": "Yeni başlık"}})
    edit = analyze_product(edited)
    assert edit.fields["focus_keyphrase"].unchanged and edit.fields["meta_description"].unchanged
    assert not edit.fields["seo_title"].unchanged and not edit.unchanged
    assert edit.fields["seo_title"].provider == "code"
    assert ("seo_title", "code") in summarize_by_field_provider([edit])
    assert csv_row(edit)["meta_description_provider"] == "fake"


def test_products_without_yoast_in_the_marker_do_not_count_for_those_fields():
    marker = {"description": "a", "short_description": "b", "provider": "groq"}
    edit = analyze_product(make_product(eyla_generated=json.dumps(marker)))
    assert set(edit.fields) == {"description", "short_description"}
    assert summarize([edit]).avg_edit_rate["seo_title"] is None
    assert [field for field, _ in summarize_by_field_provider([edit])] == ["description", "short_description"]


# --- few-shot examples -------------------------------------------------------------------------

EXAMPLES = json.loads((CONFIG_DIR / "seo.json").read_text(encoding="utf-8"))["metadesc"]["examples"]
CLASS_STONES = {"pearl": ["Tatlı Su İncisi"], "stone": ["Hematit"], "mixed": ["Hematit", "Tatlı Su İncisi"]}


@pytest.mark.parametrize("example", EXAMPLES, ids=[e["keyphrase"] for e in EXAMPLES])
def test_every_config_example_passes_the_validator(example):
    product = make_product(stone_types=CLASS_STONES[example["classes"][-1]])
    assert make_generator().metadesc_problems(product, example["text"], example["keyphrase"], "") == []


def test_there_are_six_examples():
    assert len(EXAMPLES) == 6


@pytest.mark.parametrize(("start", "ok"), [(69, True), (70, False)])
def test_keyphrase_must_start_within_the_first_70_characters(start, ok):
    text = padded("a" * (start - 1) + " hematit bileklik", 140)
    assert text.index("hematit") == start
    assert (not any("first 70 characters" in p for p in problems(text))) is ok


def test_late_keyphrase_is_regenerated():
    late = padded("a " * 40 + "hematit bileklik", 140)
    writer = Writer(late, GOOD)
    draft = make_generator(writer).generate(make_product())
    assert draft.seo["meta_description"] == GOOD
    assert "first 70 characters" in writer.meta_prompts[1]


@pytest.mark.parametrize("stones", CLASS_STONES.values(), ids=CLASS_STONES)
def test_the_prompt_sent_to_the_model_contains_all_six_examples(stones):
    writer = Writer()
    make_generator(writer).generate(make_product(stone_types=stones))
    for example in EXAMPLES:
        assert f"Focus keyphrase: {example['keyphrase']}\n{example['text']}" in writer.meta_prompts[0]


def test_prompt_asks_for_look_and_occasion_not_sensations():
    prompt = make_generator().build_metadesc_prompt(make_product(), "hematit bileklik", "y")
    assert (
        "Describe the look (shine, color, form, style) and where it fits (kombin, gün boyu, özel günler), "
        "like the examples. Never describe physical sensations (temperature, weight, touch) or the "
        "customer's feelings."
    ) in prompt
    assert "feels when worn" not in prompt
    assert "closing phrase" in prompt
    assert "within the first 70 characters" in prompt
    assert prompt.index("do not mention any color") > prompt.index(EXAMPLES[0]["text"])


SENSATIONS = ["teninizde", "serin", "hafif his", "hissettir"]


@pytest.mark.parametrize(
    ("replacement", "phrase"),
    [("Teninizde", "teninizde"), ("serinlik", "serin"), ("hafif hissi", "hafif his"), ("hissettirir", "hissettir")],
)
def test_sensation_words_are_rejected_in_the_meta_description(replacement, phrase):
    assert phrase in problems(GOOD.replace("kolayca", replacement))


def test_sensation_words_match_only_at_a_word_start():
    assert problems(GOOD.replace("kolayca", "eserin")) == []


def test_sensation_words_are_banned_for_the_meta_description_only():
    generator = make_generator()
    prompt = generator.build_metadesc_prompt(make_product(), "hematit bileklik", "y")
    banned_line = next(line for line in prompt.splitlines() if line.startswith("Do not use any of these words"))
    assert all(phrase in banned_line for phrase in SENSATIONS)
    assert generator.find_banned("serin bir his") == []
    assert "teninizde" not in generator.build_prompt(make_product())


def test_draft_keeps_the_meta_description_prompt_that_was_sent_last():
    writer = Writer("kısa", GOOD)
    draft = make_generator(writer).generate(make_product())
    assert draft.metadesc_prompt == writer.meta_prompts[-1]


def test_draft_has_no_meta_description_prompt_when_none_was_sent():
    assert make_generator().generate(make_product(yoast={"meta_description": "x"})).metadesc_prompt == ""
