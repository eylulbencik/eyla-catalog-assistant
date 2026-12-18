"""The short description sentence: written by the LLM, checked by code, template as the last resort."""

import json
from pathlib import Path

import pytest
from rich.console import Console
from test_autofill import FIXED_NOW, FakeClient, NullStore
from test_seo import Writer as SeoWriter

from eyla.autofill import run_autofill
from eyla.fallback import FallbackGenerator
from eyla.generator import SHORT_FALLBACK, SHORT_LLM, SuggestionGenerator
from eyla.models import Product

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
VALID = "Gerçek tatlı su incileriyle hazırlanan kolye, günlük kombinleri tamamlar. 🐚"
PENDANT_VALID = "Gerçek tatlı su incilerinden barok inci uçlu kolye, boynunuzda zarif bir ışıltı bırakır. 🐚"


class ShortWriter:
    """Fake provider: scripted short sentences (the last one repeats); the intro is fixed."""

    model = "test-model"

    def __init__(self, *sentences: str) -> None:
        self.sentences = list(sentences)
        self.short_prompts: list[str] = []

    def write_intro(self, product, prompt):
        if not prompt.startswith("Write the short"):
            return "Sade bir tasarım."
        self.short_prompts.append(prompt)
        return self.sentences.pop(0) if len(self.sentences) > 1 else self.sentences[0]


def make_product(name="Tatlı Su İncisi Kolye", stones=("Tatlı Su İncisi",), category="Kolye", **kw) -> Product:
    base = dict(
        id=1, name=name, status="draft", price=None, categories=[category], stone_types=list(stones),
        necklace_lengths=["40 cm", "50 cm"], metal=["Paslanmaz Çelik"], bracelet_sizes=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    return Product(**{**base, **kw})


def generator(writer) -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", writer,
        CONFIG_DIR / "examples.json",
    )


PENDANT = "Barok Uçlu Tatlı Su İncisi Kolye"


# --- accepted ----------------------------------------------------------------------------------

def test_a_valid_sentence_is_accepted_and_written_by_the_llm():
    writer = ShortWriter(VALID)
    draft = generator(writer).generate(make_product())
    assert draft.short_source == SHORT_LLM and len(writer.short_prompts) == 1
    assert draft.short_description.splitlines()[0] == VALID
    assert draft.short_description.splitlines()[1] == "Tatlı Su İncisi · Paslanmaz Çelik · 40–50 cm"  # code


def test_a_valid_sentence_with_the_pendant_shape_is_accepted():
    draft = generator(ShortWriter(PENDANT_VALID)).generate(make_product(PENDANT))
    assert draft.short_source == SHORT_LLM


def test_another_emoji_is_replaced_by_the_closing_symbol():
    draft = generator(ShortWriter(VALID.replace("🐚", "✨"))).generate(make_product())
    assert draft.short_description.splitlines()[0] == VALID


# --- rejected ----------------------------------------------------------------------------------

def problems(text, product=None) -> list[str]:
    return generator(ShortWriter(VALID)).short_problems(product or make_product(), text)


def test_valid_sentences_have_no_problems():
    assert problems(VALID) == [] and problems(PENDANT_VALID, make_product(PENDANT)) == []


def test_a_verb_ending_in_yor_is_rejected():
    found = problems("Gerçek tatlı su incileriyle hazırlanan kolye, günlük kombinleri tamamlıyor. 🐚")
    assert any("simple present" in p for p in found)


def test_a_sentence_without_the_pendant_shape_is_rejected():
    found = problems(VALID, make_product(PENDANT))
    assert any("pendant shape is missing" in p and "barok inci uçlu" in p for p in found)


def test_the_pendant_shape_alone_is_not_enough_without_the_tip_word():
    assert problems("Barok tatlı su incileriyle hazırlanan kolye, boynunuzda ışıldar. 🐚", make_product(PENDANT))


@pytest.mark.parametrize(("text", "expected"), [
    ("Gerçek tatlı su incileriyle hazırlanan kolye, günlük kombinleri tamamlar.", "end with an emoji"),
    ("Bu kolye gerçek tatlı su incileriyle hazırlanır. 🐚", "must not start with 'Bu'"),
    ("Gerçek tatlı su incileri parlar. Kolye boynunuzda durur. 🐚", "exactly one sentence"),
    ("Gerçek tatlı su incileriyle hazırlanan kolye, " + "günlük " * 20 + "kombinleri tamamlar. 🐚", "longer than 120"),
    ("Gerçek ametist taşlarıyla hazırlanan kolye, günlük kombinleri tamamlar. 🐚", "name the material"),
    ("Gerçek tatlı su incileriyle hazırlanan bileklik, günlük kombinleri tamamlar. 🐚", "name the product type"),
    ("Gerçek tatlı su incileriyle hazırlanan kolye, günlük kombinleri tamamladı. 🐚", "simple present"),
    ("Gerçek tatlı su incileriyle hazırlanan kolye, eşsiz, kusursuz ve muhteşem bir görünüm sunar. 🐚", "praise adjectives"),
    ("Gerçek tatlı su incileriyle hazırlanan kolye, zamansız şıklık sunar. 🐚", "banned phrase"),
])
def test_each_rule_is_checked(text, expected):
    assert any(expected in p for p in problems(text)), problems(text)


def test_a_softened_product_type_is_still_found():
    text = "Gerçek tatlı su incilerinin parlaklığı, bilekliğe zarif bir hava katar. 🐚"
    assert problems(text, make_product(category="Bileklik", name="İnci Bileklik")) == []


def test_pearl_wording_is_rejected_for_a_stone_only_product():
    found = problems("Hematit taşlarıyla hazırlanan gerçek inci kolye, günlük kombinleri tamamlar. 🐚",
                     make_product("Hematit Kolye", ("Hematit",)))
    assert any("forbidden wording" in p for p in found)


# --- tries and fallback ------------------------------------------------------------------------

def test_a_rejected_sentence_is_regenerated_and_told_why():
    writer = ShortWriter(VALID.replace("tamamlar", "tamamlıyor"), VALID)
    draft = generator(writer).generate(make_product())
    assert draft.short_source == SHORT_LLM and len(writer.short_prompts) == 2
    assert "simple present" in writer.short_prompts[1]


def test_three_failures_fall_back_to_the_template():
    writer = ShortWriter(VALID.replace("tamamlar", "tamamlıyor"))
    product = make_product()
    draft = generator(writer).generate(product)
    assert len(writer.short_prompts) == 3
    assert draft.short_source == SHORT_FALLBACK and draft.short_template_id
    template = generator(writer)._short.build(product)
    assert draft.short_description.splitlines()[0] == f"{template} 🐚"


def test_a_missing_pendant_three_times_falls_back():
    writer = ShortWriter(VALID)
    draft = generator(writer).generate(make_product(PENDANT))
    assert len(writer.short_prompts) == 3 and draft.short_source == SHORT_FALLBACK


def autofill_marker(writer) -> dict:
    client = FakeClient([make_product().model_copy(update={"categories": ["İnci Kolye"]})])
    chain = FallbackGenerator([("fake", generator(writer))])
    run_autofill(
        client, chain, NullStore(), write=True, limit=1, console=Console(record=True),
        missing_fields=lambda p: [], now=lambda: FIXED_NOW,
    )
    return json.loads(client.writes[0][3][-1]["value"])["fields"]


def test_the_marker_records_the_llm_provider_for_a_written_sentence():
    assert autofill_marker(ShortWriter(VALID))["short_description"] == {"provider": "fake", "model": "test-model"}


def test_the_marker_records_template_fallback():
    fields = autofill_marker(ShortWriter("x"))
    assert fields["short_description"]["provider"] == "template-fallback"
    assert fields["short_description"]["model"]  # the template id


# --- the prompts carry the same facts ----------------------------------------------------------

def test_the_short_prompt_states_the_pendant_and_the_other_facts():
    prompt = generator(ShortWriter(VALID)).build_short_prompt(
        make_product("Eylora Serisi Barok Uçlu Tatlı Su İncisi Kolye")
    )
    assert "Only the pendant is a barok pearl; the other pearls are not barok." in prompt
    assert "pendant wording: barok inci uçlu" in prompt and "'barok inci uçlu'" in prompt
    assert "product type: kolye" in prompt and "materials: gerçek tatlı su incileri" in prompt
    assert "series name: Eylora Serisi" in prompt
    assert "at most 120 characters" in prompt and "never a verb ending in -yor" in prompt


def test_the_short_prompt_has_no_pendant_lines_without_a_pendant():
    prompt = generator(ShortWriter(VALID)).build_short_prompt(make_product("Barok Tatlı Su İncisi Kolye"))
    assert "pendant" not in prompt and "pearl shape (from the name): barok" in prompt


def test_the_meta_description_prompt_and_check_use_the_pendant():
    gen = generator(SeoWriter())
    product = make_product(PENDANT, categories=["İnci Kolye"])
    prompt = gen.build_metadesc_prompt(product, "tatlı su incisi kolye", "x")
    assert "Only the pendant is a barok pearl; the other pearls are not barok." in prompt
    assert "written like 'barok inci uçlu'" in prompt
    text = "Barok inci uçlu tatlı su incisi kolye, boynunuzda doğal bir ışıltı olarak günlük kombinlerinize eşlik eder."
    assert not any("pendant" in p for p in gen.metadesc_problems(product, text, "tatlı su incisi kolye", "x"))
    missing = gen.metadesc_problems(product, text.replace("Barok inci uçlu ", ""), "tatlı su incisi kolye", "x")
    assert any("pendant shape is missing" in p for p in missing)


# --- subject and "tasarla" -----------------------------------------------------------------------

def test_a_sentence_where_the_pearls_design_the_necklace_is_rejected():
    text = "Gerçek tatlı su incileri kolye modelini zarafetle tasarlar 🐚"
    found = problems(text)
    assert any("banned phrase: tasarl" in p for p in found), found


@pytest.mark.parametrize("word", ["tasarlanmış", "tasarlandı", "tasarladık", "tasarlıyor"])
def test_every_form_of_tasarla_is_rejected_in_the_short_sentence(word):
    assert any("tasarl" in p for p in problems(f"Gerçek tatlı su incilerinden {word} kolye, günlük kombinlere uyar. 🐚"))


def test_the_short_prompt_states_the_subject_rule():
    prompt = generator(ShortWriter(VALID)).build_short_prompt(make_product())
    assert "The subject is the product (kolye, bileklik, set) or the wearer." in prompt
    assert "never perform an action" in prompt and "say nothing about making, designing or crafting" in prompt
    assert "tasarl" in prompt  # listed with the banned phrases


def test_tasarla_is_also_rejected_in_the_intro_and_the_meta_description():
    gen = generator(ShortWriter(VALID))
    product = make_product()
    assert ("false_craft", "tasarl") in gen.find_banned("Bu kolye özenle tasarlandı.")
    assert any("tasarl" in p for p in gen.metadesc_problems(product, "Kolye zarafetle tasarlar.", "kolye", ""))
