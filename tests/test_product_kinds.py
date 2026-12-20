"""Earring length / ring size attributes, category-aware warnings and non-worn products."""

from pathlib import Path

import pytest

from eyla import _missing_fields, _size
from eyla.generator import SHORT_FALLBACK, SHORT_LLM, SuggestionGenerator
from eyla.models import Product

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
BODY_WORDS = ["boynunuzda", "bileğinizde", "kulağınızda", "parmağınızda", "üzerinizde", "teninizde", "takın", "takarken"]


def make_product(category="Küpe", name="Tatlı Su İncisi Küpe", **kw) -> Product:
    base = dict(
        id=1, name=name, status="draft", price=None, categories=[category], stone_types=["Tatlı Su İncisi"],
        metal=["Paslanmaz Çelik"], pearl_size=["8 mm"], bracelet_sizes=[], necklace_lengths=[],
        clasp_types=["Kanca"], extension_chain=["Yok"], image_urls=[],
    )
    return Product(**{**base, **kw})


class Writer:
    """Scripted short sentences and intros (the last of each repeats)."""

    model = "test-model"

    def __init__(self, shorts=("Sade bir cümle.",), intros=("Sade bir tasarım.",)):
        self.shorts, self.intros = list(shorts), list(intros)
        self.prompts: list[str] = []

    def write_intro(self, product, prompt):
        self.prompts.append(prompt)
        queue = self.shorts if prompt.startswith("Write the short") else self.intros
        return queue.pop(0) if len(queue) > 1 else queue[0]


def generator(writer=None) -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json",
        writer or Writer(["Gerçek tatlı su incileriyle hazırlanan küpe, günlük kombinleri tamamlar. 🐚"]),
        CONFIG_DIR / "examples.json",
    )


# --- parsing -----------------------------------------------------------------------------------

def test_both_attributes_are_parsed_from_the_api():
    product = Product.from_api({
        "id": 1, "name": "x", "status": "draft", "price": "",
        "attributes": [
            {"slug": "pa_kupe-boyu", "options": ["2 cm", "3 cm"]},
            {"slug": "pa_yuzuk-olcusu", "options": ["16", "17"]},
        ],
    })
    assert product.earring_lengths == ["2 cm", "3 cm"]
    assert product.ring_sizes == ["16", "17"]


def test_missing_attributes_parse_to_empty_lists():
    product = Product.from_api({"id": 1, "name": "x", "status": "draft", "price": ""})
    assert product.earring_lengths == [] and product.ring_sizes == []


def test_products_table_size_column_shows_both():
    text = _size(make_product(earring_lengths=["2 cm", "3 cm"], ring_sizes=["16", "17"]))
    assert "E: 2–3 cm" in text and "R: 16, 17" in text


# --- warnings ----------------------------------------------------------------------------------

@pytest.mark.parametrize("category", ["Küpe", "İnci Küpe"])
def test_earring_categories_warn_without_a_length(category):
    assert "earring length" in _missing_fields(make_product(category))
    assert "earring length" not in _missing_fields(make_product(category, earring_lengths=["2 cm"]))


def test_ring_category_warns_without_a_size():
    assert "ring size" in _missing_fields(make_product("Yüzük"))
    assert "ring size" not in _missing_fields(make_product("Yüzük", ring_sizes=["17"]))


def test_ring_and_earring_warnings_do_not_cross():
    assert "ring size" not in _missing_fields(make_product("Küpe"))
    assert "earring length" not in _missing_fields(make_product("Yüzük"))


@pytest.mark.parametrize("category", ["Anahtarlık", "Çanta Aksesuarı"])
def test_non_worn_categories_never_get_size_warnings(category):
    missing = _missing_fields(make_product(category))
    assert not [label for label in missing if any(w in label for w in ("size", "length"))]


# --- spec lines --------------------------------------------------------------------------------

def test_spec_lines_show_both_labels_when_filled():
    specs = generator().build_specs(make_product(earring_lengths=["2 cm"], ring_sizes=["16", "17"]))
    assert "Küpe boyu: 2 cm" in specs and "Yüzük ölçüsü: 16, 17" in specs


def test_spec_lines_leave_out_empty_values():
    specs = "\n".join(generator().build_specs(make_product()))
    assert "Küpe boyu" not in specs and "Yüzük ölçüsü" not in specs


# --- kinds -------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("category", "kind"),
    [("Anahtarlık", "non_worn"), ("Çanta Aksesuarı", "non_worn"), ("Küpe", "worn"), ("Yüzük", "worn"), ("Bileklik", "worn")],
)
def test_kind_comes_from_the_category_map(category, kind):
    assert generator().product_kind(make_product(category)) == kind


# --- non-worn guard ----------------------------------------------------------------------------

@pytest.mark.parametrize("word", BODY_WORDS)
def test_non_worn_guard_rejects_body_words(word):
    product = make_product("Anahtarlık", "İnci Anahtarlık")
    found = [phrase for _, phrase in generator().find_wording_violations(product, f"Bir tasarım, {word} güzel durur")]
    assert word in found


def test_worn_products_may_use_body_words():
    for category in ("Küpe", "Yüzük", "Kolye"):
        product = make_product(category)
        assert generator().find_wording_violations(product, "kulağınızda, parmağınızda, boynunuzda, takın") == []


def test_non_worn_intro_with_a_body_word_triggers_the_regenerate_loop():
    writer = Writer(intros=["Çantanızda ve boynunuzda zarif durur.", "Çantanıza zarif bir ışıltı katar."])
    draft = generator(writer).generate(make_product("Anahtarlık", "İnci Anahtarlık"))
    assert "boynunuzda" not in draft.intro
    intro_prompts = [p for p in writer.prompts if p.startswith("Write the intro")]
    assert len(intro_prompts) == 2 and "boynunuzda" in intro_prompts[1].split("rejected")[1]


def test_non_worn_short_sentence_with_a_body_word_is_rejected():
    product = make_product("Anahtarlık", "İnci Anahtarlık")
    problems = generator().short_problems(
        product, "Gerçek tatlı su incileriyle hazırlanan anahtarlık, günlük kullanımda boynunuzda durur. 🐚"
    )
    assert any("boynunuzda" in p for p in problems)


def test_non_worn_meta_description_with_a_body_word_is_rejected():
    product = make_product("Anahtarlık", "İnci Anahtarlık")
    text = "Tatlı su incisi anahtarlık, elde dizilen incileriyle günlük kullanımda şık durur ve parmağınızda parlar, her kombine uyar."
    problems = generator().metadesc_problems(product, text, "tatlı su incisi anahtarlık", "")
    assert any("parmağınızda" in p for p in problems)


def test_non_worn_prompts_carry_the_rule_and_worn_prompts_do_not():
    keychain, earring = make_product("Anahtarlık", "İnci Anahtarlık"), make_product("Küpe")
    g = generator()
    for build in (g.build_prompt, g.build_short_prompt):
        assert "not worn on the body" in build(keychain)
        assert "not worn on the body" not in build(earring)
    meta = g.build_metadesc_prompt(keychain, "tatlı su incisi anahtarlık", "")
    assert "not worn on the body" in meta
    assert "bileğinizde" not in meta.split("Examples of the desired tone")[1]


def test_non_worn_short_falls_back_to_a_neutral_template():
    writer = Writer(["Boynunuzda zarif durur. 🐚"])
    for pid in range(5):
        draft = generator(writer).generate(make_product("Çanta Aksesuarı", "İnci Çanta Aksesuarı", id=pid))
        assert draft.short_source == SHORT_FALLBACK
        assert not [w for w in BODY_WORDS if w in draft.short_description]


def test_non_worn_care_and_fixed_lines_keep_packaging_and_shipping():
    draft = generator().generate(make_product("Anahtarlık", "İnci Anahtarlık"))
    fixed = generator()._template["fixed_text"]
    assert fixed["packaging"] in draft.full_text and fixed["shipping"] in draft.full_text


def test_care_line_that_mentions_wearing_is_skipped_for_non_worn_only():
    g = generator()
    g._template["fixed_text"]["care"] = ["Takarken parfüm sıkmayın.", "Sabunla yıkamayın."]
    assert g._care_lines(make_product("Anahtarlık")) == ["Sabunla yıkamayın."]
    assert g._care_lines(make_product("Küpe")) == ["Takarken parfüm sıkmayın.", "Sabunla yıkamayın."]


# --- short description templates --------------------------------------------------------------

@pytest.mark.parametrize(
    ("category", "dative", "place"),
    [("Küpe", "küpeye", "kulağınızda"), ("İnci Küpe", "küpeye", "kulağınızda"), ("Yüzük", "yüzüğe", "parmağınızda")],
)
def test_earring_and_ring_case_forms(category, dative, place):
    types = generator()._short.settings["types"]
    kind = generator()._short.product_type(make_product(category))
    assert types[kind] == {"dative": dative, "place": place}


def test_non_worn_case_forms_have_no_body_words():
    g = generator()
    types = g._short.settings["types"]
    for category in ("Anahtarlık", "Çanta Aksesuarı"):
        forms = " ".join(types[g._short.product_type(make_product(category))].values())
        assert not [w for w in BODY_WORDS if w in forms]


def test_template_sentences_are_built_for_every_new_type():
    g = generator()
    for category in ("Küpe", "Yüzük", "Anahtarlık", "Çanta Aksesuarı"):
        for pid in range(6):
            sentence = g._short.build(make_product(category, id=pid))
            assert sentence.endswith(".")
            if category in ("Anahtarlık", "Çanta Aksesuarı"):
                assert not [w for w in BODY_WORDS if w in sentence]


# --- worn products are unaffected --------------------------------------------------------------

def test_worn_prompt_has_no_non_worn_rule_and_keeps_its_examples():
    g = generator()
    assert "non_worn" not in g._intro_rules(make_product("Küpe"))
    assert g.build_metadesc_prompt(make_product("Küpe"), "x", "").count("Example ") == len(g._seo.examples)


def test_worn_short_sentence_is_accepted_with_body_words():
    problems = generator().short_problems(
        make_product("Küpe"), "Gerçek tatlı su incileriyle hazırlanan küpe, kulağınızda zarif bir ışıltı bırakır. 🐚"
    )
    assert problems == []


def test_worn_care_is_unchanged():
    g = generator()
    assert g._care_lines(make_product("Küpe")) == g._template["fixed_text"]["care"]


# --- HTML-escaped text from the API -------------------------------------------------------------

def test_api_text_is_unescaped_but_html_fields_are_kept():
    product = Product.from_api({
        "id": 1, "name": "Altın &amp; Charm", "status": "draft", "price": "",
        "categories": [{"name": "Takı &amp; Aksesuar"}],
        "tags": [{"name": "altın &amp; charm"}],
        "attributes": [{"slug": "pa_metal", "options": ["Altın &amp; Gümüş"]}],
        "description": "<p>A &amp; B</p>", "short_description": "<p>x &amp; y</p>",
    })
    assert product.name == "Altın & Charm"
    assert product.categories == ["Takı & Aksesuar"]
    assert product.tags == ["altın & charm"]
    assert product.metal == ["Altın & Gümüş"]
    assert product.description == "<p>A &amp; B</p>"  # real HTML stays as it is
    assert product.short_description == "<p>x &amp; y</p>"
