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
        id=1, name="Barok İnci Bileklik", status="publish", price=None, categories=["Bileklik"],
        stone_types=["Tatlı Su İncisi"], bracelet_sizes=[], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    prompt = generator.build_prompt(product)
    assert "pearl shape word (barok, amorf, oval, yuvarlak)" in prompt
    assert "gerçek barok tatlı su incisi" in prompt


def test_draft_has_styling_tip_between_care_and_packaging(generator):
    product = Product(
        id=1, name="Test", status="publish", price=None, categories=["Bileklik"],
        stone_types=["Tatlı Su İncisi"], bracelet_sizes=[], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    blocks = generator.generate(product).full_text.split("\n\n")
    tip = "Takınız kombininizin son dokunuşu, günün sonunda ilk çıkardığınız parça olsun 🌙"
    i = blocks.index(tip)
    assert blocks[i - 1].startswith("Bakım")
    assert blocks[i + 1].startswith("Takınız, el emeğine yakışır")


def test_prompt_forbids_clasp_and_metal_in_intro(generator):
    product = Product(
        id=1, name="Test", status="publish", price=None, categories=["Bileklik"],
        stone_types=["Tatlı Su İncisi"], bracelet_sizes=[], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    prompt = generator.build_prompt(product)
    assert "Do not mention the clasp type (kilit) in the intro" in prompt
    assert "Do not mention the metal or stainless steel (çelik, paslanmaz çelik) in the intro" in prompt


# --- short description -------------------------------------------------------------------------

class StubWriter:
    def __init__(self, intro="Bu bileklik zariftir."):
        self._intro = intro

    def write_intro(self, product, prompt):
        return self._intro


def make_product(**kw) -> Product:
    base = dict(
        id=1, name="Test", status="publish", price=None, categories=["Bileklik"], stone_types=["Tatlı Su İncisi"],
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
    assert generator.build_short_specs(make_product(stone_types=[])) == ""



# --- craft phrases ----------------------------------------------------------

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


def test_craft_phrases_are_not_banned(generator):
    from eyla.generator import _load_json

    for phrase in _load_json(CONFIG_DIR / "description_template.json")["craft_phrases"]:
        assert generator.find_banned(phrase) == []


def test_buyuleyen_is_banned_as_cliche(generator):
    assert ("cliche", "büyüleyen") in generator.find_banned("Büyüleyen bir tasarım.")


# --- banned phrases in the prompt and regeneration -----------------------------------------------

class ScriptedWriter:
    """Returns the scripted texts in order (the last one repeats) and records the prompts."""

    def __init__(self, intros=()):
        self.intros = list(intros)
        self.intro_prompts: list[str] = []

    def write_intro(self, product, prompt):
        if not prompt.startswith("Write the intro"):  # the short description sentence is checked elsewhere
            return "Sade bir cümle."
        self.intro_prompts.append(prompt)
        return self.intros.pop(0) if len(self.intros) > 1 else self.intros[0]


def test_prompts_list_the_banned_phrases(generator):
    prompt = generator.build_prompt(make_product())
    assert "Do not use" in prompt
    assert "büyüleyen" in prompt and "kusur" in prompt and "iade" in prompt
    assert "kusursuz" not in prompt.split("Do not use")[1].split("\n")[0]  # allowed words are not listed


def test_banned_intro_is_regenerated_until_clean():
    writer = ScriptedWriter(intros=["Kusurlu bir parça", "Zarif bir parça"])
    draft = gen_with(writer).generate(make_product())
    assert len(writer.intro_prompts) == 2
    assert draft.intro.startswith("Zarif bir parça")
    assert draft.banned_hits == []


def test_regeneration_prompt_names_the_phrase_to_avoid():
    writer = ScriptedWriter(intros=["Kusurlu bir parça", "Zarif bir parça"])
    gen_with(writer).generate(make_product())
    assert "kusur" in writer.intro_prompts[1].split("previous attempt")[1]
    assert "previous attempt" not in writer.intro_prompts[0]


def test_still_banned_after_three_regenerations_is_reported_not_hidden():
    writer = ScriptedWriter(intros=["Kusurlu bir parça"])
    draft = gen_with(writer).generate(make_product())
    assert len(writer.intro_prompts) == 4  # first try + 3 regenerations
    assert ("worrying", "kusur") in draft.banned_hits


def test_clean_text_is_not_regenerated():
    writer = ScriptedWriter(intros=["Zarif"])
    gen_with(writer).generate(make_product())
    assert len(writer.intro_prompts) == 1


# --- few-shot examples -----------------------------------------------------------------------------

EXAMPLES_HEADER = "Examples of the desired style (do not copy, write a new text for this product)"


def load_examples() -> dict:
    from eyla.generator import _load_json

    return _load_json(CONFIG_DIR / "examples.json")


def test_intro_prompt_contains_every_intro_example(generator):
    prompt = generator.build_prompt(make_product())
    assert EXAMPLES_HEADER in prompt
    for example in load_examples()["intro"]:
        used = "pearl" in example["classes"] and not example.get("requires_name")  # a plain name: no gated example
        assert (f"{example['p1']}\n\n{example['p2']}" in prompt) == used


def test_examples_come_before_the_product_facts(generator):
    prompt = generator.build_prompt(make_product())
    assert prompt.index(EXAMPLES_HEADER) < prompt.index("Product:")


def test_prompts_have_no_examples_section_when_no_examples_file_is_given():
    plain = SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", FakeIntroWriter()
    )
    assert "Examples of the desired style" not in plain.build_prompt(make_product())


def all_example_texts() -> list[str]:
    examples = load_examples()
    return [e[k] for e in examples["intro"] for k in ("p1", "p2")] 


@pytest.mark.parametrize("text", all_example_texts())
def test_examples_contain_no_banned_phrases(generator, text):
    assert generator.find_banned(text) == []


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
    assert len(examples["intro"]) == 5 and "short" not in examples


def _plain_product() -> Product:
    return Product(
        id=1, name="Test", status="publish", price=None, categories=["Bileklik"],
        stone_types=["Tatlı Su İncisi"], bracelet_sizes=[], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )


def test_production_facts_in_the_intro_prompt(generator):
    product = _plain_product()
    facts = generator._template["production_facts"]
    assert len(facts) == 4
    prompt = generator.build_prompt(product)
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
    assert generator.find_banned("Titiz bir el işçiliğiyle elde dizdik.") == []


def test_craft_phrases_and_examples_do_not_contradict_facts(generator):
    texts = list(generator._template["craft_phrases"])
    for e in generator._examples["intro"]:
        texts += [e["p1"], e["p2"]]
    for text in texts:
        assert generator.find_banned(text) == [], text


@pytest.mark.parametrize(
    "text",
    [
        "Gerçek tatlı su incileri bu bilekliği oluşturur.",
        "İnciler zarif bir görünüm oluşturuyor.",
        "Oluşturulan tasarım sadedir.",
    ],
)
def test_oluştur_is_banned_in_all_forms(generator, text):
    assert ("false_craft", "oluştur") in generator.find_banned(text)


@pytest.mark.parametrize("text", ["Gerçek tatlı su incilerinden oluşan bileklik, sade durur.", "Kolye ve bileklikten oluşan set"])
def test_oluşan_is_not_banned(generator, text):
    assert generator.find_banned(text) == []


@pytest.mark.parametrize(
    ("phrase", "text"),
    [
        ("süslen", "Gerçek tatlı su incileriyle süslenen bileklik"),
        ("süslen", "İnciyle süslenmiş bir kolye"),
        ("süslen", "Zarifçe süslendi"),
        ("bezen", "Inciyle bezenmiş bir set"),
        ("bezen", "Bezenen bileklik"),
    ],
)
def test_decorated_wording_is_banned_as_false_craft(generator, phrase, text):
    assert ("false_craft", phrase) in generator.find_banned(text)

# --- material-aware intro ------------------------------------------------------------------------

def made_of(*stones: str, pid: int = 1) -> Product:
    return Product(
        id=pid, name="Bileklik", status="publish", price=None, categories=["Bileklik"],
        stone_types=list(stones), bracelet_sizes=[], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )


PEARL, STONE_ONLY, MIXED = made_of("Tatlı Su İncisi"), made_of("Ametist", "Hematit"), made_of("Tatlı Su İncisi", "Ametist")


@pytest.mark.parametrize(
    ("stones", "expected"),
    [
        (["Tatlı Su İncisi"], "pearl"),
        (["tatlı su incisi"], "pearl"),
        (["Ametist"], "stone"),
        (["Sedef"], "stone"),
        (["Ametist", "Hematit", "Pembe Kuvars"], "stone"),
        (["Tatlı Su İncisi", "Ametist"], "mixed"),
        (["Sitrin", "Tatlı Su İncisi", "Sedef"], "mixed"),
        ([], "pearl"),
    ],
)
def test_material_class(generator, stones, expected):
    assert generator.material_class(made_of(*stones)) == expected


def test_pearl_prompt_keeps_the_current_rules(generator):
    prompt = generator.build_prompt(PEARL)
    template = generator._template["intro_rules"]
    for key, value in template.items():
        assert f"- {key}: {value}" in prompt
    assert "about the natural variation of the pearls; it must end" in prompt


def test_mixed_prompt_limits_the_nature_sentence_to_pearls(generator):
    prompt = generator.build_prompt(MIXED)
    assert "natural variation of the pearls only" in prompt
    assert "make no nature, formation or origin claim about them" in prompt
    assert "- pearl_term: gerçek tatlı su incisi" in prompt


def test_stone_prompt_has_no_pearl_rules_and_focuses_on_look(generator):
    prompt = generator.build_prompt(STONE_ONLY)
    rules = prompt.split("Stone meanings:")[0]
    for gone in ("pearl_term", "pearl_shape", "variation_framing", "natural variation of the pearls", "gerçek tatlı su incisi"):
        assert gone not in rules
    assert "look and design of the piece" in prompt and "how the material formed" in prompt
    assert "never use the word 'inci'" in prompt


def test_examples_are_used_only_for_their_own_classes(generator):
    marker = "Examples of the desired style"
    examples = load_examples()["intro"]
    stone_only = [e for e in examples if e["classes"] == ["stone"]]
    pearl_ones = [e for e in examples if "pearl" in e["classes"] and not e.get("requires_name")]
    assert len(stone_only) == 3 and len(pearl_ones) == 1
    text = lambda e: f"{e['p1']}\n\n{e['p2']}"
    stone_prompt = generator.build_prompt(STONE_ONLY)
    assert marker in stone_prompt and all(text(e) in stone_prompt for e in stone_only)
    assert not any(text(e) in stone_prompt for e in pearl_ones)
    for product in (PEARL, MIXED):
        prompt = generator.build_prompt(product)
        assert all(text(e) in prompt for e in pearl_ones) and not any(text(e) in prompt for e in stone_only)


def test_stone_examples_have_no_pearl_wording_and_follow_the_intro_shape(generator):
    for example in (e for e in load_examples()["intro"] if e["classes"] == ["stone"]):
        full = f"{example['p1']}\n\n{example['p2']}"
        assert generator.find_wording_violations(STONE_ONLY, full) == [] and generator.find_banned(full) == []
        assert example["p2"].endswith(" ✨") and generator.ensure_ending(full) == full


def test_concrete_rule_is_gone_and_cliches_stay_banned(generator):
    for product in (PEARL, MIXED, STONE_ONLY):
        assert "concrete" not in generator.build_prompt(product)
    for phrase in ("yalınlığını taşır", "bütünlük sunan", "duruş sergiler"):
        assert ("cliche", phrase) in generator.find_banned(f"Bu parça {phrase}.")


def test_material_wording_rules_only_for_the_products_materials(generator):
    prompt = generator.build_prompt(made_of("Sedef", "Hematit"))
    assert "- Sedef: Call it 'sedef', never 'taş'" in prompt and "- Hematit: Call it 'hematit taşları'" in prompt
    assert "Akuamarin:" not in prompt
    assert "Material wording:" not in generator.build_prompt(PEARL)


@pytest.mark.parametrize(
    ("stones", "text", "phrases"),
    [
        (["Sedef"], "Sedef taşları ışıltılı.", ["sedef taş"]),
        (["Sedef"], "Sedef parçaları ışıltılı.", []),
        (["Hematit"], "Doğal hematit taşları.", ["doğal hematit"]),
        (["Hematit"], "Hematit taşları metalik bir görünüm verir.", []),
        (["Akuamarin"], "Doğal akuamarin taşlarıyla.", ["doğal akuamarin"]),
        (["Akuamarin"], "Akuamarin taşlarıyla.", []),
        (["Ametist"], "Doğal akuamarin taşlarıyla.", []),
        (["Ametist"], "Doğal hematit taşları.", []),  # the rule belongs to products that contain the material
        (["Ametist"], "İncinin parlaklığı.", ["inci"]),
        (["Tatlı Su İncisi", "Ametist"], "Her inci farklıdır.", []),
    ],
)
def test_wording_guard(generator, stones, text, phrases):
    assert [p for _, p in generator.find_wording_violations(made_of(*stones), text)] == phrases


class SequenceWriter:
    def __init__(self, *texts: str) -> None:
        self.texts, self.prompts = list(texts), []

    def write_intro(self, product, prompt):
        if not prompt.startswith("Write the intro"):  # the short description sentence is checked elsewhere
            return "Sade bir cümle."
        self.prompts.append(prompt)
        return self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]


def build(writer) -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", writer, CONFIG_DIR / "examples.json",
    )


def test_wording_violation_is_regenerated_and_told_to_the_model():
    writer = SequenceWriter("Doğal hematit taşları.\n\nÇok şık.", "Hematit taşları.\n\nÇok şık.")
    draft = build(writer).generate(made_of("Hematit", pid=2))
    assert len(writer.prompts) == 2 and "forbidden wording: doğal hematit" in writer.prompts[1]
    assert draft.intro.startswith("Hematit taşları") and draft.banned_hits == []


def test_stone_product_with_pearl_wording_retries_three_times_then_reports_it():
    writer = SequenceWriter("İnci gibi parlar.")
    draft = build(writer).generate(made_of("Ametist", pid=2))
    assert len(writer.prompts) == 1 + 3
    assert ("wording", "inci") in draft.banned_hits


# --- stone meaning lines -------------------------------------------------------------------------

def test_stone_meaning_line_format(generator):
    assert generator.stone_meaning_lines(made_of("Ametist")) == [
        "Taşın anlamı: Ametist, geleneksel olarak huzur ve sakinliğin simgesi olarak bilinir."
    ]


def test_sedef_uses_its_own_label(generator):
    assert generator.stone_meaning_lines(made_of("Sedef")) == [
        "Sedefin anlamı: Sedef, geleneksel olarak zarafet ve masumiyetin simgesi olarak bilinir."
    ]


def test_one_line_per_stone_in_attribute_order_without_the_pearl(generator):
    lines = generator.stone_meaning_lines(made_of("Sitrin", "Tatlı Su İncisi", "Sedef", "pembe kuvars", "Sitrin"))
    assert [line.split(",")[0].split(": ")[1] for line in lines] == ["Sitrin", "Sedef", "Pembe Kuvars"]
    assert lines[1].startswith("Sedefin anlamı:") and lines[0].startswith("Taşın anlamı:")


def test_pearl_only_product_has_no_meaning_lines(generator):
    assert generator.stone_meaning_lines(PEARL) == []
    draft = generator.generate(PEARL)
    assert "anlamı" not in draft.full_text


def test_every_configured_stone_has_a_line_and_no_pearl_entry(generator):
    from eyla.generator import _load_json

    meanings = _load_json(CONFIG_DIR / "stone_meanings.json")["meanings"]
    assert "Tatlı Su İncisi" not in meanings and len(meanings) == 11
    for stone in meanings:
        assert len(generator.stone_meaning_lines(made_of(stone))) == 1


def test_meaning_lines_are_added_after_the_intro_by_code(generator):
    draft = generator.generate(made_of("Ametist", "Hematit", pid=3))
    text = draft.full_text
    assert text.index(draft.intro) < text.index("Taşın anlamı: Ametist") < text.index("Taşın anlamı: Hematit") < text.index("Materyal:")
    assert generator.find_banned(text) == []


def test_mixed_product_gets_meanings_for_its_stones_only(generator):
    text = generator.generate(made_of("Tatlı Su İncisi", "Sedef", pid=4)).full_text
    assert text.count("anlamı:") == 1 and "Sedefin anlamı: Sedef," in text


def test_the_model_is_not_given_meanings_and_is_told_not_to_write_them(generator):
    prompt = generator.build_prompt(made_of("Ametist"))
    assert "Stone meanings" not in prompt and "huzur ve sakinliğin" not in prompt
    assert "Never write what a stone means" in prompt and "never say şifa, enerji, negatif, iyileştir" in prompt


@pytest.mark.parametrize("word", ["şifa", "Enerjisi", "negatif", "iyileştirici"])
def test_health_and_energy_claims_are_banned_and_regenerated(generator, word):
    assert generator.find_banned(f"Bu taş {word} verir.")
    writer = SequenceWriter(f"Bu taş {word} verir.\n\nÇok şık.", "Zarif bir parça.\n\nÇok şık.")
    draft = build(writer).generate(made_of("Ametist", pid=5))
    assert len(writer.prompts) == 2 and draft.intro.startswith("Zarif") and draft.banned_hits == []


# --- series name and set structure ---------------------------------------------------------------

def named(name: str, *stones: str) -> Product:
    return made_of(*stones).model_copy(update={"name": name})


def test_series_rule_only_when_the_title_has_a_series(generator):
    prompt = generator.build_prompt(named("Eylora Serisi Bileklik", "Ametist"))
    assert "series_name: The product name contains the series name 'Eylora Serisi'" in prompt
    assert "series_name" not in generator.build_prompt(named("Ametist Bileklik", "Ametist"))


@pytest.mark.parametrize(
    ("title", "found"),
    [
        ("Eylora Serisi İnci Set", ["set"]),
        ("İkili Bileklik", ["ikili"]),
        ("Çift Sıra İnci Kolye", ["çift sıra"]),
        ("Kolye & Bileklik Seti", ["set", "kolye & bileklik"]),
        ("Kolye&Bileklik", ["kolye & bileklik"]),
        ("Eylora Serisi Bileklik", []),
        ("Offset Bileklik", []),
    ],
)
def test_structure_words(generator, title, found):
    assert sorted(generator.structure_words(named(title))) == sorted(found)


@pytest.mark.parametrize("stones", [["Tatlı Su İncisi"], ["Ametist"], ["Tatlı Su İncisi", "Ametist"]])
def test_structure_rule_is_in_every_class(generator, stones):
    prompt = generator.build_prompt(named("Eylora Serisi Çift Sıra Set", *stones))
    assert "structure: The product name marks the structure (set, çift sıra)" in prompt
    assert "structure:" not in generator.build_prompt(named("Eylora Serisi Bileklik", *stones))


# --- ending symbol spacing and color rule --------------------------------------------------------

@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Zarif bir parça yakalar.✨", "Zarif bir parça yakalar. ✨"),
        ("Zarif bir parça yakalar.  ✨", "Zarif bir parça yakalar. ✨"),
        ("Zarif bir parça yakalar. ✨", "Zarif bir parça yakalar. ✨"),
        ("Zarif bir parça yakalar. ✨\n", "Zarif bir parça yakalar. ✨"),
        ("Zarif bir parça yakalar.", "Zarif bir parça yakalar. ✨"),
        ("İlk.\n\nİkinci.✨", "İlk.\n\nİkinci. ✨"),
    ],
)
def test_ensure_ending_puts_exactly_one_space_before_the_symbol(generator, text, expected):
    assert generator.ensure_ending(text) == expected


def test_ensure_ending_spacing_applies_to_the_generated_intro():
    draft = build(SequenceWriter("Bir.\n\nİki.✨")).generate(made_of("Ametist", pid=6))
    assert draft.intro.endswith("İki. ✨")


@pytest.mark.parametrize("stones", [["Tatlı Su İncisi"], ["Ametist"], ["Tatlı Su İncisi", "Ametist"]])
def test_color_rule_and_reminder_are_in_every_prompt(generator, stones):
    prompt = generator.build_prompt(made_of(*stones))
    assert "- no_colors: Never mention colors or tones" in prompt
    assert prompt.index("do not mention any color or tone") > prompt.rfind("Example") if "Example 1" in prompt else True
    assert prompt.index("do not mention any color or tone") < prompt.index("Product:")


def test_stone_prompt_no_longer_asks_for_color_and_tone(generator):
    assert "color, tone" not in generator.build_prompt(STONE_ONLY)


# --- "tasarla" with stones or pearls as the object ----------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "Taşlarını tasarlayıp elde dizdik.",
        "İncileri tasarladık.",
        "Hematit taşlarını özenle tasarlayarak hazırladık.",
        "Bu taşları tasarladık.",
        "Sedefi tasarlıyoruz.",
        "Pembe kuvars taşını tasarlamak zaman aldı.",
        "İNCİLERİ TASARLADIK.",
    ],
)
def test_designing_the_stones_or_pearls_is_false_craft(generator, text):
    hits = generator.find_banned(text)
    assert hits and all(group == "false_craft" for group, _ in hits)


@pytest.mark.parametrize(
    "text",
    [
        "Bu tasarım, taşların doğal dokusunu öne çıkarır.",
        "Tasarımcı bir parça.",
    ],
)
def test_the_noun_tasarim_is_still_allowed(generator, text):
    assert generator.find_banned(text) == []


@pytest.mark.parametrize(
    "text",
    [
        "Bu bileklik elde özenle tasarlandı.",
        "Taşlarının parlaklığı tasarlanmış bir bütün.",
        "Biz tasarlarız ve taşları tek tek elde dizeriz.",
        "Kolyeyi ve bilekliği tasarladık.",
        "Kolye modelini zarafetle TASARLAR.",
        "Her gün şıklık tasarlıyor.",
    ],
)
def test_any_form_of_tasarla_is_false_craft_whatever_the_subject(generator, text):
    hits = generator.find_banned(text)
    assert ("false_craft", "tasarl") in hits


def test_design_of_stones_is_regenerated_and_told_to_the_model():
    writer = SequenceWriter("Taşlarını tasarlayıp diziyoruz.\n\nÇok şık.", "Taşları tek tek diziyoruz.\n\nÇok şık.")
    draft = build(writer).generate(made_of("Ametist", pid=7))
    assert len(writer.prompts) == 2 and "taşlarını tasarlayıp" in writer.prompts[1].split("previous attempt")[1]
    assert draft.banned_hits == []


def test_prompt_forbids_every_form_of_tasarla(generator):
    assert "Never use any form of 'tasarla'" in generator.build_prompt(PEARL)
