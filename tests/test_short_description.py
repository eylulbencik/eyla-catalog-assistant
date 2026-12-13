from itertools import combinations
from pathlib import Path

import pytest

import eyla
from eyla.generator import FakeIntroWriter, SuggestionGenerator
from eyla.models import Product
from eyla.short_description import ShortDescriptionBuilder, UnsupportedProduct, capitalize_tr, lower_tr

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
PEARL = "Tatlı Su İncisi"


@pytest.fixture
def builder() -> ShortDescriptionBuilder:
    return ShortDescriptionBuilder(CONFIG_DIR / "short_description.json")


@pytest.fixture
def generator() -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", FakeIntroWriter(),
        CONFIG_DIR / "examples.json",
    )


def make_product(pid=0, stones=(PEARL,), category="Bileklik", name="Test", **kw) -> Product:
    base = dict(
        id=pid, name=name, status="publish", price=None, categories=[category], stone_types=list(stones),
        bracelet_sizes=[], necklace_lengths=[], clasp_types=[], extension_chain=[], image_urls=[],
    )
    return Product(**{**base, **kw})


# --- materials -------------------------------------------------------------------------------------

def test_pearl_only_uses_all_five_templates_in_id_order(builder):
    assert builder.build(make_product(0)) == "Gerçek tatlı su incilerinden oluşan bileklik, sade ve zarif bir görünüm sunar."
    assert builder.build(make_product(1)) == (
        "Gerçek tatlı su incileriyle elde hazırlanan bileklik, bileğinizde zarif bir ışıltı bırakır."
    )
    assert builder.build(make_product(2)) == (
        "İnce bir dokunuş arayanlar için gerçek tatlı su incileriyle hazırlanan bileklik, günlük kombinleri tamamlar."
    )
    assert builder.build(make_product(3)) == (
        "Gerçek tatlı su incilerinin parlaklığı, bu bilekliğe sade ve zarif bir hava katar."
    )
    assert builder.build(make_product(4)) == "Her tanesi gerçek tatlı su incisi olan bileklik, sadeliği ile dikkat çeker."


def test_adjective_pair_is_id_floor_div_template_count_modulo_pairs(builder):
    pairs = ["sade ve zarif", "sade ve şık", "zarif ve modern", "doğal ve zarif", "sade ve modern"]
    for pid in (0, 5, 10, 15, 20, 25):  # template 0 of 5, adjective index (id // 5) % 5
        assert f"{pairs[(pid // 5) % 5]} bir görünüm sunar." in builder.build(make_product(pid))
    # stone-only products have 3 templates: adjective index is (id // 3) % 5
    for pid in (0, 3, 6, 9, 12):
        assert f"{pairs[(pid // 3) % 5]} bir görünüm sunar." in builder.build(make_product(pid, ["Ametist"]))


def test_stone_only(builder):
    assert builder.build(make_product(0, ["Ametist"])) == (
        "Doğal ametist taşlarından oluşan bileklik, sade ve zarif bir görünüm sunar."
    )
    assert builder.build(make_product(1, ["Pembe Kuvars"])) == (
        "Doğal pembe kuvars taşlarıyla elde hazırlanan bileklik, bileğinizde zarif bir ışıltı bırakır."
    )
    assert builder.build(make_product(2, ["Mavi Kuvars"])) == (
        "İnce bir dokunuş arayanlar için mavi kuvars taşlarıyla hazırlanan bileklik, günlük kombinleri tamamlar."
    )
    assert builder.build(make_product(0, ["Hematit"])).startswith("Hematit taşlarından oluşan bileklik")
    assert builder.build(make_product(0, ["Sedef"])).startswith("Sedeften oluşan bileklik")
    assert builder.build(make_product(1, ["Sedef"])).startswith("Sedefle elde hazırlanan bileklik")


def test_stone_only_never_gets_pearl_only_templates(builder):
    for pid in range(30):
        assert "parlaklığı" not in builder.build(make_product(pid, ["Sitrin"]))
        assert "Her tanesi" not in builder.build(make_product(pid, ["Kuvars"]))


def test_pearl_plus_sedef_pearl_first_and_only_the_last_takes_the_form(builder):
    for stones in ([PEARL, "Sedef"], ["Sedef", PEARL]):  # attribute order does not matter for the pearl
        assert builder.build(make_product(0, stones)) == (
            "Gerçek tatlı su incileri ve sedeften oluşan bileklik, sade ve zarif bir görünüm sunar."
        )
    assert builder.build(make_product(1, [PEARL, "Sedef"])) == (
        "Gerçek tatlı su incileri ve sedefle elde hazırlanan bileklik, bileğinizde zarif bir ışıltı bırakır."
    )


def test_mixed_materials_never_get_pearl_only_templates(builder):
    for pid in range(30):
        sentence = builder.build(make_product(pid, [PEARL, "Sedef"]))
        assert "parlaklığı" not in sentence and "Her tanesi" not in sentence


def test_pearl_plus_hematit(builder):
    assert builder.build(make_product(1, ["Hematit", PEARL])) == (
        "Gerçek tatlı su incileri ve hematit taşlarıyla elde hazırlanan bileklik, bileğinizde zarif bir ışıltı bırakır."
    )


def test_three_materials_are_joined_with_commas_and_ve(builder):
    assert builder.build(make_product(0, [PEARL, "Ametist", "Hematit"])) == (
        "Gerçek tatlı su incileri, doğal ametist taşları ve hematit taşlarından oluşan bileklik, "
        "sade ve zarif bir görünüm sunar."
    )
    # stones keep attribute order
    assert "Hematit taşları ve doğal ametist taşlarından" in builder.build(
        make_product(0, ["Hematit", "Ametist"])
    )


def test_material_terms_match_case_insensitively(builder):
    assert builder.build(make_product(0, ["AMETİST"])) == builder.build(make_product(0, ["Ametist"]))


# --- pearl shape -----------------------------------------------------------------------------------

def test_shape_attribute_is_used_and_lowercased(builder):
    assert builder.build(make_product(0, pearl_shape=["Barok"])) == (
        "Gerçek barok tatlı su incilerinden oluşan bileklik, sade ve zarif bir görünüm sunar."
    )
    assert "Gerçek oval tatlı su incileriyle" in builder.build(make_product(1, pearl_shape=["Oval"]))
    assert "Her tanesi gerçek amorf tatlı su incisi olan" in builder.build(make_product(4, pearl_shape=["Amorf"]))


def test_shape_attribute_wins_over_the_name(builder):
    p = make_product(0, name="Oval İnci Bileklik", pearl_shape=["Barok"])
    assert "gerçek barok tatlı su" in lower_tr(builder.build(p)) and "oval" not in builder.build(p)


@pytest.mark.parametrize("word", ["Barok", "Amorf", "Oval", "Yuvarlak"])
def test_shape_falls_back_to_the_name(builder, word):
    p = make_product(0, name=f"{word} İnci Bileklik")
    assert f"gerçek {word.lower()} tatlı su incilerinden" in lower_tr(builder.build(p))


def test_no_shape_anywhere_leaves_no_double_space(builder):
    sentence = builder.build(make_product(0, name="İnci Bileklik"))
    assert "  " not in sentence and "gerçek tatlı su" in lower_tr(sentence)


def test_shape_is_ignored_for_stone_only_products(builder):
    assert builder.build(make_product(0, ["Ametist"], pearl_shape=["Barok"])) == builder.build(
        make_product(0, ["Ametist"])
    )


# --- types -------------------------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("category", "word", "dative", "place"),
    [
        ("Bileklikler", "bileklik", "bilekliğe", "bileğinizde"),
        ("Kolyeler", "kolye", "kolyeye", "boynunuzda"),
        ("Takı Setleri", "set", "sete", "üzerinizde"),
        ("Bileklik, Set", "set", "sete", "üzerinizde"),  # a set wins over its parts
    ],
)
def test_each_type_has_its_own_word_dative_and_place(builder, category, word, dative, place):
    assert f"{word}, {place} zarif bir ışıltı bırakır." in builder.build(make_product(1, category=category))
    assert f"bu {dative} sade ve zarif bir hava katar." in builder.build(make_product(3, category=category))
    assert f"olan {word}, sadeliği" in builder.build(make_product(4, category=category))


# --- unsupported products ----------------------------------------------------------------------------

@pytest.mark.parametrize("stones", [["Opal"], [PEARL, "Opal"], ["Opal", "Ametist"]])
def test_unknown_material_is_skipped_with_a_clear_reason(builder, stones):
    with pytest.raises(UnsupportedProduct, match='unknown material "Opal"'):
        builder.build(make_product(0, stones))


def test_no_material_is_unsupported(builder):
    with pytest.raises(UnsupportedProduct, match="no material"):
        builder.build(make_product(0, []))


def test_unknown_type_is_skipped_with_a_clear_reason(builder):
    with pytest.raises(UnsupportedProduct, match="unknown product type.*Küpe"):
        builder.build(make_product(0, category="Küpe"))


def test_unsupported_product_fails_before_the_llm_is_called():
    class CountingWriter(FakeIntroWriter):
        calls = 0

        def write_intro(self, product, prompt):
            type(self).calls += 1
            return super().write_intro(product, prompt)

    g = SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", CountingWriter(),
        CONFIG_DIR / "examples.json",
    )
    with pytest.raises(UnsupportedProduct):
        g.generate(make_product(0, ["Opal"]))
    assert CountingWriter.calls == 0


# --- no banned phrase anywhere -----------------------------------------------------------------------

def all_material_sets() -> list[list[str]]:
    others = ["Ametist", "Sitrin", "Kuvars", "Pembe Kuvars", "Mavi Kuvars", "Hematit", "Sedef"]
    sets = [[PEARL]] + [[s] for s in others]
    sets += [[PEARL, s] for s in others]
    sets += [[PEARL, *pair] for pair in combinations(others, 2)]
    sets += [list(pair) for pair in combinations(others, 2)]
    return sets


def test_no_rendered_template_contains_a_banned_phrase(builder, generator):
    checked = 0
    for stones in all_material_sets():
        for category in ("Bileklik", "Kolye", "Takı Seti"):
            for shape in ([], ["Barok"], ["Yuvarlak"]):
                for pid in range(30):  # covers every template x adjective pair
                    sentence = builder.build(make_product(pid, stones, category, pearl_shape=shape))
                    assert generator.find_banned(sentence) == [], sentence
                    checked += 1
    assert checked > 5000


# --- the whole short description -----------------------------------------------------------------------

def test_short_description_is_sentence_symbol_and_the_spec_line(generator):
    p = make_product(0, bracelet_sizes=["17 cm", "20 cm"], metal=["Paslanmaz Çelik"])
    assert generator.generate(p).short_description == (
        "Gerçek tatlı su incilerinden oluşan bileklik, sade ve zarif bir görünüm sunar. 🐚\n"
        "Tatlı Su İncisi · Paslanmaz Çelik · 17–20 cm"
    )


def test_stone_size_is_a_spec_line(generator):
    p = make_product(0, ["Ametist"], stone_size=["8 mm"], pearl_size=[])
    assert "Taş boyutu: 8 mm" in generator.generate(p).specs


# --- Turkish casing --------------------------------------------------------------------------------------

def test_turkish_casing_helpers():
    assert lower_tr("İNCİ Kuvars") == "inci kuvars" and lower_tr("Işık") == "ışık"
    assert capitalize_tr("ince") == "İnce" and capitalize_tr("ışık") == "Işık"


# --- attributes and required fields ------------------------------------------------------------------------

def test_product_reads_pearl_shape_and_stone_size_attributes():
    data = {
        "id": 1, "name": "x", "status": "draft",
        "attributes": [
            {"slug": "pa_inci-formu", "options": ["Barok"]},
            {"slug": "pa_tas-boyutu", "options": ["8 mm"]},
        ],
    }
    p = Product.from_api(data)
    assert p.pearl_shape == ["Barok"] and p.stone_size == ["8 mm"]


FULL = dict(metal=["Çelik"], clasp_types=["Kanca"], extension_chain=["Var"], bracelet_sizes=["17 cm"])


def test_pearl_size_is_required_only_with_pearls_and_stone_size_only_with_other_stones():
    pearl = eyla._missing_fields(make_product(0, [PEARL], **FULL))
    stone = eyla._missing_fields(make_product(0, ["Ametist"], **FULL))
    mixed = eyla._missing_fields(make_product(0, [PEARL, "Sedef"], **FULL))
    assert pearl == ["pearl size"]
    assert stone == ["stone size"]
    assert mixed == ["pearl size", "stone size"]
    done = dict(FULL, pearl_size=["8 mm"], stone_size=["8 mm"])
    assert eyla._missing_fields(make_product(0, [PEARL, "Sedef"], **done)) == []
    assert eyla._missing_fields(make_product(0, [PEARL], **dict(FULL, pearl_size=["8 mm"]))) == []
    assert eyla._missing_fields(make_product(0, ["Ametist"], **dict(FULL, stone_size=["8 mm"]))) == []
