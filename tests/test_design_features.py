"""Design features of the product name (sarmal, burgu, iki sıra, ...): prompts and the short/meta guards."""

from pathlib import Path

import pytest

from eyla.generator import SHORT_FALLBACK, SHORT_LLM, SuggestionGenerator
from eyla.models import Product

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
NAME = "Sarmal Tatlı Su İncisi Kolye"
INTRO = "Sarmal formuyla dizilmiş inci taneleri.\n\nHer incinin formu biraz farklıdır ✨"
SHORT_WITH = "Gerçek tatlı su incileriyle hazırlanan sarmal kolye, günlük kombinleri tamamlar. 🐚"
SHORT_WITHOUT = "Gerçek tatlı su incileriyle hazırlanan kolye, günlük kombinleri tamamlar. 🐚"
META_WITH = (
    "Elde dizilmiş tatlı su incisi kolye, sarmal formuyla günlük kombinlerinize kolayca uyum sağlayan, "
    "her gün severek kullanacağınız rahat bir parça."
)
META_WITHOUT = META_WITH.replace("sarmal formuyla", "ince çizgisiyle")


class Writer:
    """Fake provider: scripted shorts and metas (the last of each repeats); records every prompt."""

    model = "test-model"

    def __init__(self, shorts=(SHORT_WITH,), metas=(META_WITH,)) -> None:
        self.shorts, self.metas = list(shorts), list(metas)
        self.prompts: dict[str, list[str]] = {"intro": [], "short": [], "meta": []}

    def write_intro(self, product, prompt):
        kind = "short" if prompt.startswith("Write the short") else "meta" if prompt.startswith("Write the meta") else "intro"
        self.prompts[kind].append(prompt)
        queue = {"short": self.shorts, "meta": self.metas}.get(kind)
        if queue is None:
            return INTRO
        return queue.pop(0) if len(queue) > 1 else queue[0]


def make_product(name=NAME, **kw) -> Product:
    base = dict(
        id=1, name=name, status="draft", price=None, categories=["İnci Kolye"], stone_types=["Tatlı Su İncisi"],
        metal=["Paslanmaz Çelik"], necklace_lengths=["40 cm"], bracelet_sizes=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    return Product(**{**base, **kw})


def build(writer=None) -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", writer or Writer(),
        CONFIG_DIR / "examples.json",
    )


# --- detection ----------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("Sarmal İnci Kolye", ["sarmal"]),
        ("Sarmalı İnci Kolye", ["sarmal"]),  # a suffixed form
        ("SARMAL İNCİ KOLYE", ["sarmal"]),  # case and Turkish İ
        ("Burgu Detaylı Kolye", ["burgu"]),
        ("İki Sıra İnci Bileklik", ["iki sıra"]),
        ("İKİ SIRALI İnci Bileklik", ["iki sıra"]),
        ("Çift Sıra Kolye", ["çift sıra"]),
        ("ÇİFT SIRA Kolye", ["çift sıra"]),
        ("Katmanlı Kolye", ["katmanlı"]),
        ("Barok Uçlu Tatlı Su İncisi Kolye", ["uçlu", "barok"]),  # config order
        ("Amorf Oval İnci Küpe", ["amorf", "oval"]),
        ("Eylora Serisi Bileklik", []),
        ("Ovalbumin Kolye", ["oval"]),  # a word start is enough, like every other stem match
        ("Koval Kolye", []),  # but not the middle of a word
        ("İki Katlı Kolye", []),  # "iki" alone is not "iki sıra"
    ],
)
def test_features_are_found_in_the_product_name(name, expected):
    assert build().design_features(make_product(name)) == expected


# --- prompts ------------------------------------------------------------------------------------------

def test_features_reach_the_intro_short_and_meta_prompts_as_must_mention():
    writer = Writer()
    build(writer).generate(make_product())
    assert "design_features: The product name contains these design features: sarmal." in writer.prompts["intro"][0]
    assert "The intro must mention them" in writer.prompts["intro"][0]
    for kind in ("short", "meta"):
        prompt = writer.prompts[kind][0]
        assert "- The product name contains these design features: sarmal. The sentence must mention at least one of them" in prompt, kind


def test_all_features_of_the_name_are_listed():
    writer = Writer()
    build(writer).generate(make_product("Barok Uçlu Tatlı Su İncisi Kolye"))
    assert "design features: uçlu, barok." in writer.prompts["short"][0]


def test_no_feature_rule_without_features_in_the_name():
    writer = Writer(shorts=(SHORT_WITHOUT,), metas=(META_WITHOUT,))
    build(writer).generate(make_product("Eylora Serisi Kolye"))
    for kind in ("intro", "short", "meta"):
        assert "design features" not in writer.prompts[kind][0], kind


# --- guard: short description ------------------------------------------------------------------------

def test_a_short_without_a_feature_is_regenerated():
    writer = Writer(shorts=(SHORT_WITHOUT, SHORT_WITH))
    draft = build(writer).generate(make_product())
    assert draft.short_source == SHORT_LLM and len(writer.prompts["short"]) == 2
    assert "sarmal" in draft.short_description
    assert "must mention at least one design feature of the product name: sarmal" in writer.prompts["short"][1].split("previous attempt")[1]


def test_a_short_with_a_suffixed_feature_is_accepted():
    writer = Writer(shorts=(SHORT_WITH.replace("sarmal kolye", "sarmalı kolye"),))
    draft = build(writer).generate(make_product())
    assert draft.short_source == SHORT_LLM and len(writer.prompts["short"]) == 1


def test_one_of_several_features_is_enough():
    writer = Writer(shorts=(SHORT_WITH.replace("sarmal kolye", "barok kolye"),))
    draft = build(writer).generate(make_product("Barok Sarmal Tatlı Su İncisi Kolye"))
    assert draft.short_source == SHORT_LLM and len(writer.prompts["short"]) == 1


def test_a_short_that_never_names_a_feature_falls_back_to_the_template():
    writer = Writer(shorts=(SHORT_WITHOUT,))
    draft = build(writer).generate(make_product())
    assert draft.short_source == SHORT_FALLBACK and len(writer.prompts["short"]) == 3


def test_a_short_without_a_name_feature_is_fine_when_the_name_has_none():
    writer = Writer(shorts=(SHORT_WITHOUT,), metas=(META_WITHOUT,))
    draft = build(writer).generate(make_product("Eylora Serisi Tatlı Su İncisi Kolye"))
    assert draft.short_source == SHORT_LLM and len(writer.prompts["short"]) == 1


# --- guard: meta description -------------------------------------------------------------------------

def test_the_test_meta_descriptions_are_otherwise_valid():
    generator, product = build(), make_product()
    assert generator.metadesc_problems(product, META_WITH, "tatlı su incisi kolye", "x") == []
    assert [p for p in generator.metadesc_problems(product, META_WITHOUT, "tatlı su incisi kolye", "x")] == [
        "it must mention at least one design feature of the product name: sarmal"
    ]


def test_a_meta_description_without_a_feature_is_regenerated():
    writer = Writer(metas=(META_WITHOUT, META_WITH))
    draft = build(writer).generate(make_product())
    assert len(writer.prompts["meta"]) == 2
    assert draft.seo["meta_description"] == META_WITH and draft.seo_warnings == []
    assert "design feature of the product name: sarmal" in writer.prompts["meta"][1].split("previous attempt")[1]


def test_a_meta_description_that_never_names_a_feature_is_left_out_with_a_warning():
    writer = Writer(metas=(META_WITHOUT,))
    draft = build(writer).generate(make_product())
    assert "meta_description" not in draft.seo
    assert any("design feature of the product name" in w for w in draft.seo_warnings)
    assert len(writer.prompts["meta"]) == 4  # first try + 3 regenerations


def test_a_two_word_feature_in_the_text_is_matched_across_case():
    generator = build()
    product = make_product("İki Sıra Tatlı Su İncisi Kolye")
    assert generator.design_problems(product, "İKİ SIRALI bir kolye") == []
    assert generator.design_problems(product, "iki katlı bir kolye") != []
