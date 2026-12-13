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
        CONFIG_DIR / "examples.json",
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
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", writer,
        CONFIG_DIR / "examples.json",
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


def test_opener_comes_from_the_category(generator):
    assert generator.opener(make_product(categories=["Bileklikler"])) == "Bu bileklik"
    assert generator.opener(make_product(categories=["Kolyeler"])) == "Bu kolye"
    assert generator.opener(make_product(categories=["Takı Setleri"])) == "Bu set"
    assert generator.opener(make_product(categories=["Bileklik", "Set"])) == "Bu set"
    assert generator.opener(make_product(categories=[])) == "Bu takı"


def test_short_sentence_is_opener_middle_craft_phrase_and_symbol_then_spec_line():
    g = gen_with(StubWriter(short="sade ve zarif duruşuyla gerçek tatlı su incisinden"))
    p = make_product(
        id=1, categories=["Bileklik"], stone_types=["Tatlı Su İncisi"], bracelet_sizes=["17 cm", "20 cm"]
    )
    assert g.generate(p).short_description == (
        "Bu bileklik, sade ve zarif duruşuyla gerçek tatlı su incisinden tek tek elde dizildi. 🐚\n"
        "Tatlı Su İncisi · 17–20 cm"
    )


def test_craft_phrase_in_the_short_sentence_is_the_one_picked_for_the_product():
    g = gen_with(StubWriter())
    assert "el işçiliğiyle özenle hazırlandı. 🐚" in g.generate(make_product(id=0)).short_description
    assert "incelikle elde hazırlandı. 🐚" in g.generate(make_product(id=3)).short_description


def test_short_description_has_no_blank_second_line_without_attributes():
    draft = gen_with(StubWriter(short="zarif bir tasarım")).generate(make_product(id=1))
    assert draft.short_description == "Bu takı, zarif bir tasarım tek tek elde dizildi. 🐚"


@pytest.mark.parametrize(
    ("raw", "cleaned"),
    [
        ('  "zarif bir tasarım."  ', "zarif bir tasarım"),
        ("Sade ve zarif\nbir duruş", "sade ve zarif bir duruş"),
        ("Işıltılı bir tasarım", "ışıltılı bir tasarım"),
        ("İnci gibi bir tasarım", "inci gibi bir tasarım"),
    ],
)
def test_middle_part_is_cleaned_before_use(raw, cleaned):
    draft = gen_with(StubWriter(short=raw)).generate(make_product(id=1))
    assert draft.short_description == f"Bu takı, {cleaned} tek tek elde dizildi. 🐚"


@pytest.mark.parametrize(
    "middle",
    [
        "sade ve zarif duruşuyla gerçek barok tatlı su incisinden",
        "gerçek oval incilerden",  # "oval" is not the word "o"
        "zarif bir tasarım",
        "a" * 60,  # exactly the limit
    ],
)
def test_good_middle_parts_have_no_problems(generator, middle):
    assert generator.middle_problems(middle) == []


@pytest.mark.parametrize(
    "middle",
    [
        "özenle seçildi",  # ends like a verb: -di
        "el emeğiyle hazırlandı",  # -dı
        "zarif bir tasarım yapıldı",
        "stilinize eşlik eder",  # -r
        "o kadar zarif bir tasarım",  # the word "o"
        "süslenmiş bir tasarım",  # süslen...
        "zarifçe süslenen incilerden",
        "a" * 61,  # over 60 characters
    ],
)
def test_bad_middle_parts_are_rejected(generator, middle):
    assert generator.middle_problems(middle)


def test_rejected_middle_is_regenerated_until_valid():
    writer = ScriptedWriter(intros=["Zarif"], shorts=["özenle seçildi", "sade ve zarif bir duruşla"])
    draft = gen_with(writer).generate(make_product())
    assert len(writer.short_prompts) == 2
    assert "sade ve zarif bir duruşla" in draft.short_description
    assert "previous attempt" not in writer.short_prompts[0]
    assert "previous attempt" in writer.short_prompts[1]


def test_middle_still_rejected_after_three_regenerations_raises_a_writer_error():
    from eyla.generator import RejectedOutput
    from eyla.retry import WriterError

    writer = ScriptedWriter(intros=["Zarif"], shorts=["özenle seçildi"])
    with pytest.raises(RejectedOutput, match="ends like a verb") as e:
        gen_with(writer).generate(make_product())
    assert len(writer.short_prompts) == 4  # first try + 3 regenerations
    assert isinstance(e.value, WriterError)  # so a fallback provider can take over


def test_short_sentence_over_the_template_limit_is_reported(tmp_path):
    import json

    from eyla.generator import _load_json

    template = _load_json(CONFIG_DIR / "description_template.json")
    template["short_description"]["max_chars"] = 20
    path = tmp_path / "template.json"
    path.write_text(json.dumps(template, ensure_ascii=False), encoding="utf-8")
    g = SuggestionGenerator(path, CONFIG_DIR / "banned_phrases.json", StubWriter(), CONFIG_DIR / "examples.json")
    assert g.generate(make_product()).short_too_long is True


def test_normal_short_sentence_is_within_the_limit():
    assert gen_with(StubWriter()).generate(make_product()).short_too_long is False


def test_banned_phrase_in_the_middle_part_is_found():
    draft = gen_with(StubWriter(short="kusurlu bir görünüm")).generate(make_product())
    assert ("worrying", "kusur") in draft.banned_hits


def test_short_prompt_asks_for_only_the_middle_part_with_all_rules(generator):
    prompt = generator.build_short_prompt(make_product(id=1, name="Barok İnci Bileklik", categories=["Bileklik"]))
    assert "only the middle part" in prompt.lower()
    assert "at most 60 characters" in prompt
    assert '"Bu bileklik, <YOUR PART> tek tek elde dizildi. 🐚"' in prompt  # how it will be assembled
    assert "gerçek tatlı su incisi" in prompt  # pearl term
    assert "pearl shape word (barok, amorf, oval, yuvarlak)" in prompt
    assert "Stone meanings" in prompt
    assert "clasp type (kilit)" in prompt and "çelik, paslanmaz çelik" in prompt
    assert "Do not use" in prompt  # banned list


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


# --- few-shot examples -----------------------------------------------------------------------------

EXAMPLES_HEADER = "Examples of the desired style (do not copy, write a new text for this product)"


def load_examples() -> dict:
    from eyla.generator import _load_json

    return _load_json(CONFIG_DIR / "examples.json")


def test_intro_prompt_contains_every_intro_example(generator):
    prompt = generator.build_prompt(make_product())
    assert EXAMPLES_HEADER in prompt
    for example in load_examples()["intro"]:
        assert f"{example['p1']}\n\n{example['p2']}" in prompt


def test_short_prompt_contains_every_short_example(generator):
    prompt = generator.build_short_prompt(make_product())
    assert EXAMPLES_HEADER in prompt
    for example in load_examples()["short"]:
        assert example in prompt


def test_each_prompt_only_gets_its_own_kind_of_examples(generator):
    examples = load_examples()
    intro_prompt = generator.build_prompt(make_product())
    short_prompt = generator.build_short_prompt(make_product())
    assert all(e not in intro_prompt for e in examples["short"])
    assert all(e["p1"] not in short_prompt for e in examples["intro"])


def test_examples_come_before_the_product_facts(generator):
    prompt = generator.build_prompt(make_product())
    assert prompt.index(EXAMPLES_HEADER) < prompt.index("Product:")


def test_prompts_have_no_examples_section_when_no_examples_file_is_given():
    plain = SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", FakeIntroWriter()
    )
    assert "Examples of the desired style" not in plain.build_prompt(make_product())
    assert "Examples of the desired style" not in plain.build_short_prompt(make_product())


def all_example_texts() -> list[str]:
    examples = load_examples()
    return [e[k] for e in examples["intro"] for k in ("p1", "p2")] + examples["short"]


@pytest.mark.parametrize("text", all_example_texts())
def test_examples_contain_no_banned_phrases(generator, text):
    assert generator.find_banned(text) == []


def test_examples_follow_the_closing_symbol_rules(generator):
    examples = load_examples()
    assert all(e["p2"].endswith("✨") for e in examples["intro"])
    for middle in examples["short"]:
        assert generator.middle_problems(middle) == []


# --- consonant softening, "örül", and config validation ------------------------------------------------

def banned_generator(tmp_path, phrases, allowed=()) -> SuggestionGenerator:
    import json

    path = tmp_path / "banned.json"
    path.write_text(json.dumps({"test": list(phrases), "allowed": list(allowed)}, ensure_ascii=False), encoding="utf-8")
    return SuggestionGenerator(CONFIG_DIR / "description_template.json", path, FakeIntroWriter())


@pytest.mark.parametrize(
    ("phrase", "text"),
    [
        ("zamansız şıklık", "zarafeti ve zamansız şıklığı bir araya getiren"),  # k -> ğ
        ("renk", "Parçanın rengi çok güzel"),  # k -> g (after n)
        ("renk", "Renkli bir parça"),  # unsoftened suffix still works
        ("kitap", "Kitabı okudum"),  # p -> b
        ("kanat", "Kanadı kırık"),  # t -> d
        ("ağaç", "Ağacı büyük"),  # ç -> c
        ("zamansız şıklık", "Zamansız Şıklığı"),  # case-insensitive
    ],
)
def test_find_banned_matches_softened_stems(tmp_path, phrase, text):
    assert banned_generator(tmp_path, [phrase]).find_banned(text) == [("test", phrase)]


@pytest.mark.parametrize(
    ("phrase", "text"),
    [
        ("renk", "Parça güzel"),
        ("renk", "Sarenk"),  # must start at a word boundary
        ("kanat", "Kanaldaki"),  # the stem must be complete
        ("hata", "Hatırlayın"),  # phrases not ending in k/p/t/ç are not softened
    ],
)
def test_find_banned_softening_does_not_overmatch(tmp_path, phrase, text):
    assert banned_generator(tmp_path, [phrase]).find_banned(text) == []


def test_allowed_words_still_override_softened_matches(tmp_path):
    g = banned_generator(tmp_path, ["renk"], allowed=["rengarenk"])
    assert g.find_banned("Rengarenk taşlar") == []
    assert g.find_banned("Rengi güzel") == [("test", "renk")]


def test_real_config_catches_the_softened_cliche(generator):
    assert ("cliche", "zamansız şıklık") in generator.find_banned("zarafeti ve zamansız şıklığı")


@pytest.mark.parametrize("word", ["örüldü", "örülmüş", "örülerek", "Örüldü", "elde örülmüş bir bileklik"])
def test_oruel_is_banned_in_all_forms(generator, word):
    assert ("cliche", "örül") in generator.find_banned(word)


def test_oruel_does_not_ban_unrelated_words(generator):
    assert generator.find_banned("örnek bir tasarım") == []


def test_no_craft_phrase_and_no_example_contains_a_banned_phrase(generator):
    from eyla.generator import _load_json

    craft = _load_json(CONFIG_DIR / "description_template.json")["craft_phrases"]
    examples = load_examples()
    texts = craft + all_example_texts()
    offenders = {text: hits for text in texts if (hits := generator.find_banned(text))}
    assert offenders == {}
    assert "incelikle elde hazırlandı" in craft and "incelikle elde örüldü" not in craft
    assert len(examples["intro"]) == 3 and len(examples["short"]) == 2


def _plain_product() -> Product:
    return Product(
        id=1, name="Test", status="publish", price=None, categories=[],
        stone_types=[], bracelet_sizes=[], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )


def test_production_facts_in_intro_and_short_prompts(generator):
    product = _plain_product()
    facts = generator._template["production_facts"]
    assert len(facts) == 4
    for prompt in (generator.build_prompt(product), generator.build_short_prompt(product)):
        assert "Facts (never contradict):" in prompt
        for fact in facts:
            assert fact in prompt
    assert "never as shaping, carving, polishing or processing" in generator.build_prompt(product)


@pytest.mark.parametrize(
    "text",
    ["el işçiliğiyle şekillendirilmiş", "Ustalarımız dizdi.", "ustalıkla hazırlandı", "ekibimiz çalıştı"],
)
def test_false_craft_is_caught(generator, text):
    assert any(group == "false_craft" for group, _ in generator.find_banned(text))


def test_honest_craft_wording_is_not_caught(generator):
    assert generator.find_banned("Titiz bir el işçiliğiyle tasarladık ve elde dizdik.") == []


def test_craft_phrases_and_examples_do_not_contradict_facts(generator):
    texts = list(generator._template["craft_phrases"])
    for e in generator._examples["intro"]:
        texts += [e["p1"], e["p2"]]
    texts += generator._examples["short"]
    for text in texts:
        assert generator.find_banned(text) == [], text
