"""Image understanding: color filtering, alt text validation, regeneration, and writing."""

import json
import sqlite3
from pathlib import Path

import pytest
from fake_tags import FakeTagCatalogue
from rich.console import Console

from eyla.apply import Outcome, apply_description
from eyla.generator import FakeIntroWriter, SuggestionGenerator
from eyla.models import Product, ProductImage
from eyla.retry import WriterError
from eyla.seo import YOAST_KEYS
from eyla.vision import (
    RESPONSE_SCHEMA,
    AllVisionWritersFailed,
    ColorRules,
    GeminiVisionWriter,
    ImageData,
    VisionService,
    alt_problems,
)
from eyla.vision_fill import fill_vision

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
GOOD_ALT = "Tatlı su incilerinden elde dizilmiş, sade ve zarif beyaz bileklik, yakın çekim detayı"
OTHER_ALT = "Beyaz tatlı su incilerinin sıralı dizilişini gösteren bileklik detayı, düz zeminde"


def console() -> Console:
    return Console(file=open("/dev/null", "w"), width=120)


def make_product(images=((1, ""), (2, "")), tags=(), category="Bileklik", **kw) -> Product:
    base = dict(
        id=7, name="Tatlı Su İncisi Bileklik", status="draft", price=None, categories=[category],
        stone_types=["Tatlı Su İncisi"], metal=["Paslanmaz Çelik"], bracelet_sizes=["17 cm"], necklace_lengths=[],
        clasp_types=[], extension_chain=[], image_urls=[],
        images=[ProductImage(id=i, src=f"https://img.invalid/{i}.jpg", alt=a) for i, a in images],
        tags=list(tags),
    )
    return Product(**{**base, **kw})


SUMMARY = "Tek sıra beyaz inci taneleri ince bir telde dizilmiş."


def answer(colors, summary=SUMMARY, **alts) -> str:
    return json.dumps({
        "colors": colors, "visual_summary": summary, "alt_texts": [{"image_id": int(k[1:]), "alt": v} for k, v in alts.items()],
    }, ensure_ascii=False)


class FakeVisionWriter:
    """Scripted answers (the last one repeats). Records every request."""

    def __init__(self, *answers: str, name="gemini", model="vision-test") -> None:
        self.answers, self.name, self.model = list(answers), name, model
        self.calls: list[tuple[list[int], str]] = []

    def describe(self, product, images, prompt):
        self.calls.append(([i.id for i in images], prompt))
        return self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]


class FailingWriter:
    name, model = "gemini", "broken"

    def describe(self, product, images, prompt):
        raise WriterError("HTTP 503")


def checker() -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", FakeIntroWriter(),
        CONFIG_DIR / "examples.json",
    )


def service(*writers, fetched=None) -> VisionService:
    pairs = [(w.name, w) for w in writers]
    fetch = lambda image: ImageData(id=image.id, mime="image/jpeg", data=b"x")  # noqa: E731
    if fetched is not None:
        fetch = lambda image: fetched.append(image.id) or ImageData(image.id, "image/jpeg", b"x")  # noqa: E731
    return VisionService(pairs, checker(), CONFIG_DIR / "colors.json", CONFIG_DIR / "vision.json", fetch=fetch)


# --- colors ------------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def colors() -> ColorRules:
    return ColorRules(CONFIG_DIR / "colors.json")


def test_allowed_colors_are_the_configured_ones(colors):
    assert colors.allowed == [
        "beyaz", "somon", "pastel", "pembe", "lila", "mor", "mavi", "yeşil", "siyah", "gri",
        "altın", "gümüş", "çok renkli", "metalik",
    ]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (["pembe", "mavi"], ["pembe", "mavi"]),
        (["Pembe"], ["pembe"]),  # case does not matter
        (["turuncu", "pembe"], ["pembe"]),  # unknown dropped
        (["turuncu"], []),
        (["pembe", "mavi", "yeşil"], ["pembe", "mavi"]),  # at most two
        (["pembe", "pembe"], ["pembe"]),
        (["metalik"], []),  # a finish is never alone
        (["metalik", "altın"], ["altın", "metalik"]),
        (["yeşil", "metalik"], ["yeşil", "metalik"]),
        (["metalik", "gri"], ["gri", "metalik"]),  # metalik + gri is allowed
        (["metalik", "altın", "mavi"], ["altın", "metalik"]),  # finish + exactly one base color
        (["metalik", "turuncu"], []),
        ("pembe", []),
        (None, []),
        ([1, None], []),
    ],
)
def test_color_filtering(colors, raw, expected):
    assert colors.filter(raw) == expected


# --- alt text ----------------------------------------------------------------------------------------

@pytest.fixture(scope="module")
def alt_rules():
    return service(FakeVisionWriter("{}")).alt


def problems(alt_rules, alt, product=None) -> list[str]:
    return alt_problems(checker(), alt_rules, product or make_product(), alt)


def test_a_good_alt_text_is_valid(alt_rules):
    assert 60 <= len(GOOD_ALT) <= 125
    assert problems(alt_rules, GOOD_ALT) == []


def test_alt_length_limits(alt_rules):
    assert any("characters" in p for p in problems(alt_rules, "Beyaz bileklik"))
    assert any("characters" in p for p in problems(alt_rules, GOOD_ALT + " " + "uzun " * 20))


def test_alt_without_emoji_or_hashtag(alt_rules):
    assert any("emoji" in p for p in problems(alt_rules, GOOD_ALT[:-2] + " ✨"))
    assert any("hashtag" in p for p in problems(alt_rules, GOOD_ALT + " #takı"))


@pytest.mark.parametrize("start", ["Resim", "Görsel", "Fotoğraf", "görselde", "Fotoğrafta"])
def test_alt_must_not_start_with_picture_words(alt_rules, start):
    assert any("must not start" in p for p in problems(alt_rules, f"{start}: {GOOD_ALT}"))


def test_alt_may_contain_picture_words_after_the_start(alt_rules):
    assert not any("must not start" in p for p in problems(alt_rules, f"Beyaz bileklik, {GOOD_ALT} fotoğraf"))


def test_alt_must_not_name_a_stone_the_product_does_not_have(alt_rules):
    assert any("ametist" in p for p in problems(alt_rules, GOOD_ALT.replace("incilerinden", "ametist taşlarından")))


def test_alt_must_not_name_pearls_on_a_stone_only_product(alt_rules):
    product = make_product(stone_types=["Ametist"], name="Ametist Bileklik")
    assert any("inci" in p for p in problems(alt_rules, GOOD_ALT, product))


def test_alt_stone_that_the_product_has_is_fine(alt_rules):
    product = make_product(stone_types=["Pembe Kuvars"], name="Pembe Kuvars Bileklik")
    alt = "Doğal pembe kuvars taşlarının yumuşak tonlarını ve sade çizgisini gösteren bileklik detayı"
    assert problems(alt_rules, alt, product) == []


def test_alt_must_not_name_a_metal_the_product_does_not_have(alt_rules):
    product = make_product(metal=["Altın Kaplama"])
    assert any("çelik" in p for p in problems(alt_rules, GOOD_ALT.replace("sade ve", "paslanmaz çelik ve"), product))


def test_alt_banned_phrases_and_false_craft_apply(alt_rules):
    assert any("banned" in p for p in problems(alt_rules, GOOD_ALT.replace("sade ve zarif", "eşsiz zarafet")))
    assert any(
        "banned" in p for p in problems(alt_rules, "Elde hazırladığımız bileklikte taşları tasarladık ve incileri dizdik, beyaz")
    )


def test_alt_of_a_non_worn_product_has_no_body_words(alt_rules):
    keychain = make_product(category="Anahtarlık", name="İnci Anahtarlık")
    alt = "Tatlı su incilerinden elde dizilmiş beyaz anahtarlık, paslanmaz çelik halkası ile boynunuzda durur şekilde"
    assert any("boynunuzda" in p for p in problems(alt_rules, alt, keychain))
    assert not any("boynunuzda" in p for p in problems(alt_rules, alt, make_product()))


# --- the service -------------------------------------------------------------------------------------

def test_all_images_go_in_one_request_with_the_product_data():
    writer = FakeVisionWriter(answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT))
    fetched: list[int] = []
    draft = service(writer, fetched=fetched).analyze(make_product())
    assert fetched == [1, 2] and len(writer.calls) == 1
    assert writer.calls[0][0] == [1, 2]
    assert "Tatlı Su İncisi Bileklik" in writer.calls[0][1] and "Paslanmaz Çelik" in writer.calls[0][1]
    assert draft.colors == ["beyaz"] and draft.alt_texts == {1: GOOD_ALT, 2: OTHER_ALT}
    assert draft.provider == "gemini" and draft.model == "vision-test"


def test_invalid_colors_are_regenerated_then_dropped():
    writer = FakeVisionWriter(answer(["turuncu"], a1=GOOD_ALT, a2=OTHER_ALT))
    draft = service(writer).analyze(make_product())
    assert len(writer.calls) == 4  # the first try and 3 regenerations
    assert draft.colors == [] and set(draft.alt_texts) == {1, 2}
    assert draft.warnings and "colors" in draft.warnings[0]
    assert "rejected" in writer.calls[1][1]


def test_regeneration_stops_as_soon_as_everything_is_valid():
    writer = FakeVisionWriter(answer(["turuncu"], a1=GOOD_ALT, a2="kısa"), answer(["beyaz"], a1="x", a2=OTHER_ALT))
    draft = service(writer).analyze(make_product())
    assert len(writer.calls) == 2
    assert draft.colors == ["beyaz"] and draft.alt_texts == {1: GOOD_ALT, 2: OTHER_ALT}  # valid ones are kept
    assert draft.warnings == []


def test_an_alt_text_that_never_passes_is_left_out():
    writer = FakeVisionWriter(answer(["beyaz"], a1=GOOD_ALT, a2="Görsel " + OTHER_ALT))
    draft = service(writer).analyze(make_product())
    assert draft.alt_texts == {1: GOOD_ALT} and len(writer.calls) == 4
    assert "image 2" in draft.warnings[0]


def test_malformed_json_counts_as_a_failed_try():
    writer = FakeVisionWriter("not json", answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT))
    assert service(writer).analyze(make_product()).colors == ["beyaz"]


def test_only_images_with_an_empty_alt_are_asked_for():
    writer = FakeVisionWriter(answer(["beyaz"], a2=OTHER_ALT))
    draft = service(writer).analyze(make_product(images=((1, "Mevcut alt"), (2, ""))))
    assert list(draft.alt_texts) == [2]
    assert "ids: 2" in writer.calls[0][1]


def marker(**stored) -> str:
    return json.dumps({"visual_summary": SUMMARY, **stored}, ensure_ascii=False)


def test_nothing_to_do_without_images_or_when_everything_is_set():
    writer = FakeVisionWriter("{}")
    assert service(writer).analyze(make_product(images=())) is None
    done = make_product(images=((1, "alt"),), tags=["beyaz"], eyla_generated=marker())
    draft = service(writer).analyze(done)
    assert draft.colors == [] and draft.alt_texts == {} and draft.visual_summary == ""  # nothing new
    assert (draft.known_colors, draft.known_summary) == (["beyaz"], SUMMARY)  # but the facts are kept
    assert writer.calls == []


def test_a_color_tag_means_colors_are_not_asked_again():
    writer = FakeVisionWriter(answer([], a1=GOOD_ALT, a2=OTHER_ALT))
    draft = service(writer).analyze(make_product(tags=["Beyaz"]))
    assert draft.colors == [] and draft.warnings == [] and len(writer.calls) == 1


def test_second_model_answers_when_the_first_fails():
    second = FakeVisionWriter(answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT), name="gemini-lite", model="lite")
    draft = service(FailingWriter(), second).analyze(make_product())
    assert draft.provider == "gemini-lite" and draft.model == "lite"


def test_all_models_failing_is_an_error():
    with pytest.raises(AllVisionWritersFailed, match="HTTP 503"):
        service(FailingWriter()).analyze(make_product())


def test_gemini_writer_sends_all_images_in_one_request_as_json():
    from types import SimpleNamespace

    writer = GeminiVisionWriter("key", "m")
    seen: list = []

    def generate_content(model, contents, config=None):
        seen.append((contents, config))
        return SimpleNamespace(text='{"colors": [], "alt_texts": []}')

    writer._client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
    images = [ImageData(1, "image/jpeg", b"a"), ImageData(2, "image/png", b"b")]
    assert writer.describe(make_product(), images, "PROMPT") == '{"colors": [], "alt_texts": []}'
    contents, config = seen[0]
    assert len(seen) == 1 and contents[-1] == "PROMPT" and len(contents) == 5
    assert config.response_mime_type == "application/json" and config.response_json_schema


# --- writing -----------------------------------------------------------------------------------------

class FakeStore:
    def __init__(self, events, fail=False):
        self.events, self.fail, self.saved = events, fail, []

    def save(self, product_id, fields):
        if self.fail:
            raise sqlite3.OperationalError("disk full")
        self.events.append("backup")
        self.saved.append(fields)


class FakeWoo:
    """In-memory product with images, tags and media alt texts; records every write in order."""

    def __init__(self, events, product: Product) -> None:
        self.events, self.product = events, product
        self.catalogue = FakeTagCatalogue({"beyaz": 5, **{t: 50 + i for i, t in enumerate(product.tags)}})
        self.alt_writes: list[tuple[int, str]] = []
        self.meta: list = []
        self.updates = 0

    def get_product(self, product_id):
        return self.product

    def find_tag(self, name):
        return self.catalogue.find_tag(name)

    def create_tag(self, name):
        self.events.append(f"create_tag:{name}")
        return self.catalogue.create_tag(name)

    def update_image_alt(self, media_id, alt_text):
        self.events.append(f"alt:{media_id}")
        self.alt_writes.append((media_id, alt_text))
        images = [i.model_copy(update={"alt": alt_text}) if i.id == media_id else i for i in self.product.images]
        self.product = self.product.model_copy(update={"images": images})

    def update_meta(self, product_id, meta_data, tag_ids=None):
        self.events.append("meta")
        self.updates += 1
        self.meta = meta_data
        if tag_ids is not None:
            self.product = self.product.model_copy(update={"tags": self.catalogue.names(tag_ids)})


def fill(woo, events, *writers, write=True, answer_="y", fail_backup=False):
    return fill_vision(
        woo, service(*writers), FakeStore(events, fail_backup), 7, write=write, ask=lambda _: answer_,
        console=console(),
    )


GOOD = answer(["metalik", "altın"], a1=GOOD_ALT, a2=OTHER_ALT)


def test_vision_dry_run_writes_nothing():
    events: list = []
    woo = FakeWoo(events, make_product())
    assert fill(woo, events, FakeVisionWriter(GOOD), write=False) is Outcome.DRY_RUN
    assert events == [] and woo.alt_writes == []


def test_vision_declined_writes_nothing():
    events: list = []
    woo = FakeWoo(events, make_product())
    assert fill(woo, events, FakeVisionWriter(GOOD), answer_="n") is Outcome.DECLINED
    assert events == []


def test_vision_backup_happens_before_any_write():
    events: list = []
    woo = FakeWoo(events, make_product(tags=["inci"]))
    assert fill(woo, events, FakeVisionWriter(GOOD)) is Outcome.WRITTEN
    assert events[0] == "backup"
    assert events.index("backup") < min(i for i, e in enumerate(events) if e.startswith(("alt:", "meta", "create_tag")))


def test_vision_backup_holds_the_old_alt_values_and_tags():
    events: list = []
    woo = FakeWoo(events, make_product(images=((1, ""), (2, "")), tags=["inci"]))
    store = FakeStore(events)
    fill_vision(woo, service(FakeVisionWriter(GOOD)), store, 7, write=True, ask=lambda _: "y", console=console())
    assert store.saved[0]["image_alt:1"] == "" and store.saved[0]["image_alt:2"] == ""
    assert json.loads(store.saved[0]["tags"]) == ["inci"]


def test_failed_backup_blocks_every_write():
    events: list = []
    woo = FakeWoo(events, make_product())
    assert fill(woo, events, FakeVisionWriter(GOOD), fail_backup=True) is Outcome.BACKUP_FAILED
    assert woo.alt_writes == [] and woo.updates == 0


def test_only_empty_alt_texts_are_written():
    events: list = []
    woo = FakeWoo(events, make_product(images=((1, "Mağazadaki alt"), (2, ""))))
    writer = FakeVisionWriter(answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT))
    assert fill(woo, events, writer) is Outcome.WRITTEN
    assert woo.alt_writes == [(2, OTHER_ALT)]
    assert {i.id: i.alt for i in woo.product.images}[1] == "Mağazadaki alt"


def test_an_alt_filled_in_the_store_meanwhile_is_never_overwritten():
    events: list = []
    woo = FakeWoo(events, make_product())
    original = woo.get_product
    calls = {"n": 0}

    def get_product(product_id):
        calls["n"] += 1
        if calls["n"] == 2:  # the re-read right before writing: someone filled image 1
            woo.product = woo.product.model_copy(update={"images": [
                woo.product.images[0].model_copy(update={"alt": "Elle yazılmış"}), woo.product.images[1],
            ]})
        return original(product_id)

    woo.get_product = get_product
    assert fill(woo, events, FakeVisionWriter(GOOD)) is Outcome.WRITTEN
    assert [i for i, _ in woo.alt_writes] == [2]


def test_colors_are_merged_with_the_existing_tags_and_created_only_when_writing():
    events: list = []
    woo = FakeWoo(events, make_product(tags=["inci", "bileklik"]))
    assert fill(woo, events, FakeVisionWriter(answer(["gümüş"], a1=GOOD_ALT, a2=OTHER_ALT)), write=False) is Outcome.DRY_RUN
    assert woo.catalogue.lookups == [] and woo.catalogue.created == []  # no lookup, no creation in a dry run
    assert fill(woo, events, FakeVisionWriter(answer(["gümüş"], a1=GOOD_ALT, a2=OTHER_ALT))) is Outcome.WRITTEN
    assert woo.catalogue.created == ["gümüş"]
    assert woo.product.tags[-1] == "gümüş" and set(woo.product.tags) >= {"inci", "bileklik"}


def test_an_existing_color_tag_is_looked_up_not_created():
    events: list = []
    woo = FakeWoo(events, make_product(tags=["inci"]))
    assert fill(woo, events, FakeVisionWriter(answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT))) is Outcome.WRITTEN
    assert woo.catalogue.created == [] and "beyaz" in woo.product.tags


def test_the_marker_records_provider_and_model_per_field():
    events: list = []
    woo = FakeWoo(events, make_product())
    assert fill(woo, events, FakeVisionWriter(GOOD)) is Outcome.WRITTEN
    marker = json.loads(next(m["value"] for m in woo.meta if m["key"] == "_eyla_generated"))
    assert marker["fields"]["colors"] == {"provider": "gemini", "model": "vision-test"}
    assert marker["fields"]["alt_text"] == {"provider": "gemini", "model": "vision-test"}
    assert marker["colors"] == "altın, metalik"
    assert json.loads(marker["alt_text"]) == {"1": GOOD_ALT, "2": OTHER_ALT}


def test_an_unreadable_marker_is_left_alone():
    events: list = []
    woo = FakeWoo(events, make_product(eyla_generated="not json"))
    assert fill(woo, events, FakeVisionWriter(GOOD)) is Outcome.WRITTEN
    assert not any(m["key"] == "_eyla_generated" for m in woo.meta)


def test_nothing_is_written_when_the_product_has_nothing_to_fill():
    events: list = []
    woo = FakeWoo(events, make_product(images=((1, "alt"),), tags=["beyaz"], eyla_generated=marker()))
    assert fill(woo, events, FakeVisionWriter(GOOD)) is Outcome.NOTHING
    assert events == []


# --- apply with vision -------------------------------------------------------------------------------

class ApplyClient(FakeWoo):
    """FakeWoo plus what `apply_description` needs from a client."""

    def __init__(self, events, product):
        super().__init__(events, product)
        self.description = ""

    def get_product(self, product_id):
        return self.product

    def update_content(self, product_id, description, short_description, meta_data, tag_ids=None):
        self.events.append("write")
        self.meta = meta_data
        yoast = {name: m["value"] for m in meta_data for name, key in YOAST_KEYS.items() if m["key"] == key}
        self.product = self.product.model_copy(
            update={"description": description, "short_description": short_description, "yoast": yoast}
        )
        if tag_ids is not None:
            self.product = self.product.model_copy(update={"tags": self.catalogue.names(tag_ids)})


def test_apply_writes_colors_and_only_empty_alts_after_the_backup():
    events: list = []
    product = make_product(images=((1, "Var olan alt"), (2, "")), description="", short_description="")
    client = ApplyClient(events, product)
    outcome = apply_description(
        client, checker(), FakeStore(events), 7, write=True, ask=lambda _: "y", console=console(),
        vision=service(FakeVisionWriter(answer(["beyaz"], a2=OTHER_ALT))),
    )
    assert outcome is Outcome.WRITTEN
    assert events[0] == "backup" and "write" in events
    assert client.alt_writes == [(2, OTHER_ALT)]
    assert "beyaz" in client.product.tags
    marker = json.loads(next(m["value"] for m in client.meta if m["key"] == "_eyla_generated"))
    assert marker["fields"]["colors"]["provider"] == "gemini" and "alt_text" in marker["fields"]


def test_apply_still_writes_texts_when_the_image_model_fails():
    events: list = []
    client = ApplyClient(events, make_product(description="", short_description=""))
    outcome = apply_description(
        client, checker(), FakeStore(events), 7, write=True, ask=lambda _: "y", console=console(),
        vision=service(FailingWriter()),
    )
    assert outcome is Outcome.WRITTEN and client.alt_writes == []


# --- visual summary -----------------------------------------------------------------------------------

def test_the_visual_summary_is_asked_for_and_kept():
    writer = FakeVisionWriter(answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT))
    draft = service(writer).analyze(make_product())
    assert draft.visual_summary == SUMMARY
    assert "Visual summary" in writer.calls[0][1] and "only what is visible" in writer.calls[0][1]


def test_the_schema_requires_the_visual_summary():
    assert "visual_summary" in RESPONSE_SCHEMA["required"]
    assert RESPONSE_SCHEMA["properties"]["visual_summary"] == {"type": "string"}


def test_a_summary_with_a_structure_the_name_does_not_state_is_regenerated():
    writer = FakeVisionWriter(
        answer(["beyaz"], summary="İki sıra beyaz inci taneleri dizilmiş.", a1=GOOD_ALT, a2=OTHER_ALT),
        answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT),
    )
    draft = service(writer).analyze(make_product())
    assert draft.visual_summary == SUMMARY and len(writer.calls) == 2
    assert "visual summary: forbidden wording: iki sıra" in writer.calls[1][1]


def test_a_summary_with_a_structure_the_name_states_is_kept():
    writer = FakeVisionWriter(answer(["beyaz"], summary="İki sıra beyaz inci taneleri dizilmiş.", a1=GOOD_ALT, a2=OTHER_ALT))
    draft = service(writer).analyze(make_product(name="İki Sıra Tatlı Su İncisi Bileklik"))
    assert draft.visual_summary == "İki sıra beyaz inci taneleri dizilmiş." and len(writer.calls) == 1


def test_a_summary_that_never_passes_is_left_out_with_a_warning():
    writer = FakeVisionWriter(answer(["beyaz"], summary="Göz alıcı bir bileklik.", a1=GOOD_ALT, a2=OTHER_ALT))
    draft = service(writer).analyze(make_product())
    assert draft.visual_summary == "" and draft.colors == ["beyaz"]
    assert any("visual summary" in w for w in draft.warnings)


def test_a_missing_summary_counts_as_a_failed_try():
    raw = json.dumps({"colors": ["beyaz"], "alt_texts": [
        {"image_id": 1, "alt": GOOD_ALT}, {"image_id": 2, "alt": OTHER_ALT}]}, ensure_ascii=False)
    writer = FakeVisionWriter(raw, answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT))
    assert service(writer).analyze(make_product()).visual_summary == SUMMARY and len(writer.calls) == 2
