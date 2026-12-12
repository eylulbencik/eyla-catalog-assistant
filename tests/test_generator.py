from pathlib import Path

import pytest

from eyla.generator import FakeIntroWriter, SuggestionGenerator
from eyla.models import Product

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


@pytest.fixture
def generator() -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json",
        CONFIG_DIR / "banned_phrases.json",
        FakeIntroWriter(),
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Bu taş kusurlu görünebilir.", [("worrying", "kusur")]),
        ("Kusursuz bir işçilik.", []),
        ("Hatalı bir parça.", [("worrying", "hata")]),
        ("Hatasız bir parça.", []),
        ("Zamanla kararması normaldir.", [("worrying", "kararma")]),
    ],
)
def test_find_banned_handles_turkish_suffixes(generator, text, expected):
    assert generator.find_banned(text) == expected


def test_ensure_ending_appends_symbol_to_last_paragraph_only(generator):
    intro = "Bu bileklik günlük kullanıma uygundur.\n\nHer inci doğanın farklı bir dokunuşudur."
    assert generator.ensure_ending(intro) == f"{intro} ✨"


def test_ensure_ending_keeps_two_paragraph_intro_that_already_ends_with_symbol(generator):
    intro = "Bu bileklik zariftir.\n\nHer inci benzersizdir ✨"
    assert generator.ensure_ending(intro) == intro


def test_prompt_contains_pearl_shape_rule(generator):
    product = Product(
        id=1, name="Barok İnci Bileklik", status="publish", price=None, categories=[],
        stone_types=[], bracelet_sizes=[], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    prompt = generator.build_prompt(product)
    assert "pearl shape word (barok, amorf, oval, yuvarlak)" in prompt
    assert "gerçek barok tatlı su incisi" in prompt


def test_draft_has_styling_tip_between_care_and_packaging(generator):
    product = Product(
        id=1, name="Test", status="publish", price=None, categories=[],
        stone_types=[], bracelet_sizes=[], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    blocks = generator.generate(product).full_text.split("\n\n")
    tip = "Takınız kombininizin son dokunuşu, günün sonunda ilk çıkardığınız parça olsun 🌙"
    i = blocks.index(tip)
    assert blocks[i - 1].startswith("Bakım")
    assert blocks[i + 1].startswith("Takınız, el emeğine yakışır")


def test_prompt_forbids_clasp_and_metal_in_intro(generator):
    product = Product(
        id=1, name="Test", status="publish", price=None, categories=[],
        stone_types=[], bracelet_sizes=[], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    prompt = generator.build_prompt(product)
    assert "Do not mention the clasp type (kilit) in the intro" in prompt
    assert "Do not mention the metal or stainless steel (çelik, paslanmaz çelik) in the intro" in prompt


# --- short description -------------------------------------------------------------------------

class StubWriter:
    def __init__(self, intro="Bu bileklik zariftir.", short="Zarif bir tasarım"):
        self._intro, self._short = intro, short

    def write_intro(self, product, prompt):
        return self._intro

    def write_short(self, product, prompt):
        return self._short


def make_product(**kw) -> Product:
    base = dict(
        id=1, name="Test", status="publish", price=None, categories=[], stone_types=[],
        bracelet_sizes=[], necklace_lengths=[], clasp_types=[], extension_chain=[], image_urls=[],
    )
    return Product(**{**base, **kw})


def gen_with(writer) -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", writer
    )


def test_short_specs_for_bracelet(generator):
    p = make_product(
        stone_types=["Tatlı Su İncisi"], metal=["Paslanmaz Çelik"],
        bracelet_sizes=["17 cm", "18 cm", "20 cm"],
    )
    assert generator.build_short_specs(p) == "Tatlı Su İncisi · Paslanmaz Çelik · 17–20 cm"


def test_short_specs_for_necklace_uses_necklace_length(generator):
    p = make_product(
        stone_types=["Tatlı Su İncisi"], metal=["Paslanmaz Çelik"],
        necklace_lengths=["40 cm", "45 cm"],
    )
    assert generator.build_short_specs(p) == "Tatlı Su İncisi · Paslanmaz Çelik · 40–45 cm"


def test_short_specs_skips_missing_metal(generator):
    p = make_product(stone_types=["Tatlı Su İncisi"], bracelet_sizes=["17 cm", "20 cm"])
    assert generator.build_short_specs(p) == "Tatlı Su İncisi · 17–20 cm"


def test_short_specs_empty_when_nothing_known(generator):
    assert generator.build_short_specs(make_product()) == ""


def test_short_description_is_sentence_with_ending_then_spec_line():
    g = gen_with(StubWriter(short="Zarif bir tasarım"))
    p = make_product(stone_types=["Tatlı Su İncisi"], bracelet_sizes=["17 cm", "20 cm"])
    assert g.generate(p).short_description == "Zarif bir tasarım 🐚\nTatlı Su İncisi · 17–20 cm"


def test_short_description_has_no_blank_second_line_without_attributes():
    draft = gen_with(StubWriter(short="Zarif bir tasarım 🐚")).generate(make_product())
    assert draft.short_description == "Zarif bir tasarım 🐚"


def test_short_sentence_over_120_chars_is_reported():
    draft = gen_with(StubWriter(short="a" * 119)).generate(make_product())  # 119 + " 🐚" = 121
    assert draft.short_too_long is True


def test_short_sentence_of_exactly_120_chars_is_fine():
    draft = gen_with(StubWriter(short="a" * 118)).generate(make_product())  # 118 + " 🐚" = 120
    assert draft.short_too_long is False


def test_banned_phrase_in_short_sentence_is_found():
    draft = gen_with(StubWriter(short="Kusurlu görünebilir")).generate(make_product())
    assert ("worrying", "kusur") in draft.banned_hits


def test_short_prompt_contains_all_rules(generator):
    prompt = generator.build_short_prompt(make_product(name="Barok İnci Bileklik"))
    assert "at most 120 characters" in prompt
    assert "🐚" in prompt
    assert "gerçek tatlı su incisi" in prompt  # pearl term
    assert "pearl shape word (barok, amorf, oval, yuvarlak)" in prompt
    assert "Stone meanings" in prompt
    assert "clasp type (kilit)" in prompt and "çelik, paslanmaz çelik" in prompt


# --- craft phrases / short prompt extras ----------------------------------------------------------

def test_same_product_always_gets_the_same_craft_phrase(generator):
    p = make_product(id=52508)
    assert {generator.craft_phrase(p) for _ in range(5)} == {generator.craft_phrase(p)}


def test_different_ids_can_get_different_craft_phrases(generator):
    phrases = {generator.craft_phrase(make_product(id=i)) for i in range(4)}
    assert len(phrases) == 4


def test_craft_phrase_is_picked_by_id_modulo(generator):
    from eyla.generator import _load_json

    phrases = _load_json(CONFIG_DIR / "description_template.json")["craft_phrases"]
    assert generator.craft_phrase(make_product(id=len(phrases) + 1)) == phrases[1]


def test_chosen_craft_phrase_is_in_the_short_prompt(generator):
    p = make_product(id=3)
    prompt = generator.build_short_prompt(p)
    assert generator.craft_phrase(p) in prompt
    assert "naturally" in prompt


def test_short_prompt_asks_for_natural_grammatical_sentence_without_intro_words(generator):
    prompt = generator.build_short_prompt(make_product(), intro="Bu bileklik zariftir.")
    assert "grammatical" in prompt and "natural" in prompt
    assert "do not reuse" in prompt.lower()
    assert "Bu bileklik zariftir." in prompt


def test_generate_passes_the_intro_to_the_short_prompt():
    class Spy(StubWriter):
        def write_short(self, product, prompt):
            self.prompt = prompt
            return super().write_short(product, prompt)

    spy = Spy(intro="Benzersiz bir giriş cümlesi")
    gen_with(spy).generate(make_product())
    assert "Benzersiz bir giriş cümlesi" in spy.prompt


def test_craft_phrases_are_not_banned(generator):
    from eyla.generator import _load_json

    for phrase in _load_json(CONFIG_DIR / "description_template.json")["craft_phrases"]:
        assert generator.find_banned(phrase) == []


def test_buyuleyen_is_banned_as_cliche(generator):
    assert ("cliche", "büyüleyen") in generator.find_banned("Büyüleyen bir tasarım.")


# --- banned phrases in the prompt and regeneration -----------------------------------------------

class ScriptedWriter:
    """Returns the scripted texts in order (the last one repeats) and records the prompts."""

    def __init__(self, intros=(), shorts=()):
        self.intros, self.shorts = list(intros), list(shorts)
        self.intro_prompts: list[str] = []
        self.short_prompts: list[str] = []

    def write_intro(self, product, prompt):
        self.intro_prompts.append(prompt)
        return self.intros.pop(0) if len(self.intros) > 1 else self.intros[0]

    def write_short(self, product, prompt):
        self.short_prompts.append(prompt)
        return self.shorts.pop(0) if len(self.shorts) > 1 else self.shorts[0]


def test_prompts_list_the_banned_phrases(generator):
    for prompt in (generator.build_prompt(make_product()), generator.build_short_prompt(make_product())):
        assert "Do not use" in prompt
        assert "büyüleyen" in prompt and "kusur" in prompt and "iade" in prompt
        assert "kusursuz" not in prompt.split("Do not use")[1].split("\n")[0]  # allowed words are not listed


def test_banned_intro_is_regenerated_until_clean():
    writer = ScriptedWriter(intros=["Kusurlu bir parça", "Zarif bir parça"], shorts=["Zarif"])
    draft = gen_with(writer).generate(make_product())
    assert len(writer.intro_prompts) == 2
    assert draft.intro.startswith("Zarif bir parça")
    assert draft.banned_hits == []


def test_regeneration_prompt_names_the_phrase_to_avoid():
    writer = ScriptedWriter(intros=["Kusurlu bir parça", "Zarif bir parça"], shorts=["Zarif"])
    gen_with(writer).generate(make_product())
    assert "kusur" in writer.intro_prompts[1].split("previous attempt")[1]
    assert "previous attempt" not in writer.intro_prompts[0]


def test_banned_short_sentence_is_regenerated_too():
    writer = ScriptedWriter(intros=["Zarif"], shorts=["Hatalı olabilir", "Zarif bir dokunuş"])
    draft = gen_with(writer).generate(make_product())
    assert len(writer.short_prompts) == 2
    assert draft.banned_hits == []


def test_still_banned_after_three_regenerations_is_reported_not_hidden():
    writer = ScriptedWriter(intros=["Kusurlu bir parça"], shorts=["Zarif"])
    draft = gen_with(writer).generate(make_product())
    assert len(writer.intro_prompts) == 4  # first try + 3 regenerations
    assert ("worrying", "kusur") in draft.banned_hits


def test_clean_text_is_not_regenerated():
    writer = ScriptedWriter(intros=["Zarif"], shorts=["Zarif"])
    gen_with(writer).generate(make_product())
    assert len(writer.intro_prompts) == 1 and len(writer.short_prompts) == 1
