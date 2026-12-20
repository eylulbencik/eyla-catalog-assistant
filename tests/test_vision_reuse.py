"""Vision facts are stored in `_eyla_generated` and reused: the model is asked only for what is missing."""

import json

from test_design_features import Writer as TextWriter
from test_design_features import build as build_generator
from test_design_features import make_product as text_product
from test_vision import (
    GOOD,
    GOOD_ALT,
    OTHER_ALT,
    SUMMARY,
    ApplyClient,
    FakeStore,
    FakeVisionWriter,
    FakeWoo,
    answer,
    console,
    fill,
    make_product,
    service,
)

from eyla.apply import Outcome, apply_description
from eyla.vision import VisionDraft, vision_marker_values

DONE = ((1, "alt bir"), (2, "alt iki"))  # every alt text already written


def marker(**stored) -> str:
    return json.dumps({"colors": "beyaz", "visual_summary": SUMMARY, **stored}, ensure_ascii=False)


def stored_marker(woo) -> dict:
    return json.loads(next(m["value"] for m in woo.meta if m["key"] == "_eyla_generated"))


# --- storing ------------------------------------------------------------------------------------------

def test_the_summary_is_stored_in_the_marker_with_its_provider():
    events: list = []
    woo = FakeWoo(events, make_product())
    assert fill(woo, events, FakeVisionWriter(GOOD)) is Outcome.WRITTEN
    data = stored_marker(woo)
    assert data["visual_summary"] == SUMMARY and data["colors"] == "altın, metalik"
    assert data["fields"]["visual_summary"] == {"provider": "gemini", "model": "vision-test"}


def test_a_summary_alone_is_written_to_the_marker():
    events: list = []
    woo = FakeWoo(events, make_product(images=DONE, tags=["beyaz"]))
    assert fill(woo, events, FakeVisionWriter(GOOD)) is Outcome.WRITTEN  # alts and colors set, no summary yet
    assert stored_marker(woo)["visual_summary"] == SUMMARY and woo.alt_writes == []


def test_apply_stores_the_summary_too():
    events: list = []
    client = ApplyClient(events, make_product(description="", short_description=""))
    outcome = apply_description(
        client, build_generator_for_vision(), FakeStore(events), 7, write=True, ask=lambda _: "y",
        console=console(), vision=service(FakeVisionWriter(GOOD)),
    )
    assert outcome is Outcome.WRITTEN and stored_marker(client)["visual_summary"] == SUMMARY


def build_generator_for_vision():
    from test_vision import checker  # noqa: PLC0415

    return checker()


def test_marker_values_carry_the_summary_only_when_there_is_one():
    assert vision_marker_values([], {}, "") == {}
    assert vision_marker_values(["beyaz"], {}, "Bir cümle.") == {"visual_summary": "Bir cümle.", "colors": "beyaz"}


# --- reusing ------------------------------------------------------------------------------------------

def test_stored_values_are_reused_without_calling_the_model():
    writer = FakeVisionWriter("{}")
    draft = service(writer).analyze(make_product(images=DONE, tags=["beyaz"], eyla_generated=marker()))
    assert writer.calls == []
    assert (draft.known_colors, draft.known_summary) == (["beyaz"], SUMMARY)
    assert (draft.colors, draft.visual_summary, draft.alt_texts) == ([], "", {})  # nothing new to write


def test_reused_values_are_never_written_again():
    events: list = []
    woo = FakeWoo(events, make_product(images=DONE, tags=["beyaz"], eyla_generated=marker()))
    assert fill(woo, events, FakeVisionWriter("{}")) is Outcome.NOTHING
    assert events == [] and woo.updates == 0


def test_colors_come_from_the_marker_when_no_color_tag_is_left():
    writer = FakeVisionWriter(answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT))
    known = service(writer).stored(make_product(eyla_generated=marker(colors="beyaz, metalik")))
    assert known.known_colors == ["beyaz", "metalik"]


def test_without_a_stored_summary_the_model_is_asked_even_when_alts_and_colors_are_set():
    writer = FakeVisionWriter(answer([], a1="", a2=""))
    draft = service(writer).analyze(make_product(images=DONE, tags=["beyaz"]))
    assert len(writer.calls) == 1
    prompt = writer.calls[0][1]
    assert "Visual summary" in prompt and "Colors: not needed" in prompt and "Alt texts: not needed" in prompt
    assert draft.visual_summary == SUMMARY and draft.known_colors == ["beyaz"]


def test_fresh_asks_again_and_the_new_summary_wins():
    new = "Sarmal biçimde dizilmiş beyaz inci taneleri."
    writer = FakeVisionWriter(answer([], summary=new))
    product = make_product(images=DONE, tags=["beyaz"], eyla_generated=marker())
    draft = service(writer).analyze(product, fresh=True)
    assert len(writer.calls) == 1 and draft.visual_summary == new
    assert draft.fact_summary == new and draft.known_summary == SUMMARY
    assert "Colors: not needed" in writer.calls[0][1]  # the color tag stays the source of colors


def test_missing_alts_are_still_asked_but_the_stored_summary_is_not():
    writer = FakeVisionWriter(answer([], a1=GOOD_ALT, a2=OTHER_ALT))
    draft = service(writer).analyze(make_product(tags=["beyaz"], eyla_generated=marker()))
    assert "Visual summary" not in writer.calls[0][1]
    assert draft.visual_summary == "" and draft.known_summary == SUMMARY and set(draft.alt_texts) == {1, 2}


def test_a_stored_summary_that_no_longer_passes_the_guards_counts_as_not_stored():
    writer = FakeVisionWriter(answer([], summary="Tek sıra beyaz inci taneleri."))
    product = make_product(images=DONE, tags=["beyaz"], eyla_generated=marker(visual_summary="Göz alıcı bir bileklik."))
    draft = service(writer).analyze(product)
    assert len(writer.calls) == 1 and draft.known_summary == "" and draft.visual_summary


def test_an_unreadable_marker_stores_nothing():
    known = service(FakeVisionWriter("{}")).stored(make_product(eyla_generated="not json"))
    assert known.known_summary == "" and known.known_colors == []


# --- the facts reach the text prompts -----------------------------------------------------------------

def test_known_facts_reach_the_text_prompts_like_new_ones():
    facts = VisionDraft(known_colors=["beyaz"], known_summary="Tek sıra inci taneleri ince bir telde dizilmiş.")
    writer = TextWriter()
    build_generator(writer).generate(text_product("Tatlı Su İncisi Kolye"), vision=facts)
    for kind in ("intro", "short", "meta"):
        prompt = writer.prompts[kind][0]
        assert "- colors: beyaz" in prompt and "- what is visible: Tek sıra inci taneleri" in prompt, kind


# --- design features from the summary -----------------------------------------------------------------

def facts(summary: str) -> VisionDraft:
    return VisionDraft(known_summary=summary)


def test_features_in_the_summary_count_like_features_in_the_name():
    generator = build_generator()
    product = text_product("Tatlı Su İncisi Kolye")
    assert generator.design_features(product) == []
    assert generator.design_features(product, facts("Burgu şeklinde bükülmüş ince bir tel.")) == ["burgu"]
    assert generator.design_features(product, facts("Sarmalı andıran bir dizilim.")) == ["sarmal"]
    assert generator.design_features(product, facts("SARMAL ve burgu detayı.")) == ["sarmal", "burgu"]


def test_name_and_summary_features_are_merged_without_repeats():
    generator = build_generator()
    product = text_product("Sarmal Tatlı Su İncisi Kolye")
    assert generator.design_features(product, facts("Sarmal bir form, burgu detayı.")) == ["sarmal", "burgu"]


def test_pearl_shapes_and_the_pendant_come_from_the_name_only():
    generator = build_generator()
    product = text_product("Tatlı Su İncisi Kolye")
    assert generator.design_features(product, facts("Barok inci uçlu, oval ve amorf taneler.")) == []
    named = text_product("Barok Tatlı Su İncisi Kolye")
    assert generator.design_features(named, facts("Oval taneler.")) == ["barok"]


def test_new_summary_features_are_used_too():
    generator = build_generator()
    product = text_product("Tatlı Su İncisi Kolye")
    assert generator.design_features(product, VisionDraft(visual_summary="Burgu şeklinde bir tel.")) == ["burgu"]


def test_a_summary_feature_reaches_the_prompts_and_the_guards():
    writer = TextWriter(
        shorts=("Gerçek tatlı su incileriyle hazırlanan kolye, günlük kombinleri tamamlar. 🐚",
                "Gerçek tatlı su incileriyle hazırlanan burgu kolye, günlük kombinleri tamamlar. 🐚"),
        metas=("Elde dizilmiş tatlı su incisi kolye, burgu detayıyla günlük kombinlerinize kolayca uyum sağlayan, "
               "her gün severek kullanacağınız rahat bir parça.",),
    )
    draft = build_generator(writer).generate(
        text_product("Tatlı Su İncisi Kolye"), vision=facts("Burgu şeklinde bükülmüş ince bir tel.")
    )
    assert "design features: burgu." in writer.prompts["intro"][0]
    assert "design features: burgu." in writer.prompts["short"][0] and "design features: burgu." in writer.prompts["meta"][0]
    assert len(writer.prompts["short"]) == 2 and "burgu" in draft.short_description  # the first short was rejected
    assert draft.seo["meta_description"].count("burgu") == 1 and draft.seo_warnings == []


def test_no_feature_rule_when_neither_name_nor_summary_has_one():
    writer = TextWriter()
    build_generator(writer).generate(text_product("Tatlı Su İncisi Kolye"), vision=facts("Tek sıra inci taneleri."))
    assert all("design features" not in writer.prompts[kind][0] for kind in ("intro", "short", "meta"))


# --- --fresh and the order of apply -------------------------------------------------------------------

def run_apply(writer, **options):
    client = ApplyClient([], make_product(images=DONE, tags=["beyaz"], eyla_generated=marker(), description="", short_description=""))
    apply_description(
        client, build_generator_for_vision(), FakeStore([]), 7, write=False, ask=lambda _: "n", console=console(),
        vision=service(writer), **options,
    )


def test_apply_reuses_the_stored_facts_and_fresh_asks_the_model_again():
    writer = FakeVisionWriter(answer([], summary="Burgu biçiminde ince bir tel."))
    run_apply(writer)
    assert writer.calls == []
    run_apply(writer, fresh=True)
    assert len(writer.calls) == 1
