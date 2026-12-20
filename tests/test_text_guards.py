"""Vision text guards (Turkish characters, no clasp/metal), the few-shot example selection and the short "X ve Y kolye" guard."""

import json
from pathlib import Path

import pytest
from test_design_features import build as build_generator
from test_design_features import make_product as necklace
from test_short_llm import ShortWriter
from test_short_llm import generator as short_generator
from test_short_llm import make_product as short_product
from test_vision import (
    GOOD_ALT,
    OTHER_ALT,
    SUMMARY,
    FakeVisionWriter,
    alt_problems,
    answer,
    checker,
    make_product,
    service,
)

from eyla.text import ascii_fold, spelling_problems

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
NEW_EXAMPLE = "Beyaz ve pembe tonlarındaki iki sıra gerçek tatlı su incisi tanelerini elde dizerek hazırladık."


# --- 1. Turkish characters ----------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("wrong", "right"),
    [
        ("tatli", "tatlı"), ("celik", "çelik"), ("farkli", "farklı"), ("sekilde", "şekilde"),
        ("tonlarindaki", "tonlarındaki"), ("takili", "takılı"), ("icinde", "içinde"),
    ],
)
def test_ascii_folded_words_are_wrong_characters(wrong, right):
    words = json.loads((CONFIG_DIR / "vision.json").read_text(encoding="utf-8"))["alt"]["spelling_words"]
    assert spelling_problems(f"Beyaz {right} bir parça", words) == []
    (message,) = spelling_problems(f"Beyaz {wrong} bir parça", words)
    assert wrong in message and right in message


def test_the_check_is_case_insensitive_and_allows_suffixes():
    words = ["tatlı", "şekilde"]
    assert spelling_problems("TATLI su, Şekilde", words) == []
    assert spelling_problems("TATLI su", words) == [] and spelling_problems("Tatli su", words) != []
    assert spelling_problems("Tatlisu", words) != []  # the suffix form too
    assert spelling_problems("Tatlılar", words) == []


def test_words_without_special_letters_are_left_alone():
    assert spelling_problems("sahiptir inci sade", ["sahiptir", "inci"]) == []


def test_ascii_fold_keeps_the_length():
    assert ascii_fold("ÇIĞ İŞÖÜ çığ") == "cig isou cig" and len(ascii_fold("İİ")) == 2


def test_an_alt_text_with_missing_turkish_characters_is_rejected():
    rules = service(FakeVisionWriter("{}")).alt
    wrong = GOOD_ALT.replace("Tatlı", "Tatli").replace("farklı", "farkli")
    assert alt_problems(checker(), rules, make_product(), GOOD_ALT) == []
    assert any("tatlı" in p for p in alt_problems(checker(), rules, make_product(), wrong))


def test_a_wrongly_spelled_alt_is_regenerated_with_the_reason():
    wrong = GOOD_ALT.replace("Tatlı", "Tatli")
    writer = FakeVisionWriter(
        answer(["beyaz"], a1=wrong, a2=OTHER_ALT), answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT)
    )
    draft = service(writer).analyze(make_product())
    assert draft.alt_texts[1] == GOOD_ALT and len(writer.calls) == 2
    assert "wrong Turkish characters" in writer.calls[1][1].split("previous attempt")[1]


def test_a_wrongly_spelled_summary_is_regenerated_and_never_kept():
    writer = FakeVisionWriter(
        answer(["beyaz"], summary="Tek sira beyaz inci taneleri farkli tonlarda.", a1=GOOD_ALT, a2=OTHER_ALT),
        answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT),
    )
    draft = service(writer).analyze(make_product())
    assert draft.visual_summary == SUMMARY and len(writer.calls) == 2
    never = FakeVisionWriter(answer(["beyaz"], summary="Farkli tonlarda inciler.", a1=GOOD_ALT, a2=OTHER_ALT))
    left_out = service(never).analyze(make_product())
    assert left_out.visual_summary == "" and any("visual summary" in w for w in left_out.warnings)


def test_the_vision_prompt_asks_for_correct_turkish_characters():
    writer = FakeVisionWriter(answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT))
    service(writer).analyze(make_product())
    assert "Write in correct Turkish with ı, ş, ç, ğ, ü, ö" in writer.calls[0][1]


# --- 2. no clasp or metal -----------------------------------------------------------------------------

@pytest.mark.parametrize(
    "word", ["klips", "kilit", "kilitli", "kapama", "çelik", "paslanmaz çelik", "altın renkli", "altın kaplama", "Kilit", "celik"]
)
def test_clasp_and_metal_words_are_rejected_in_alt_texts(word):
    rules = service(FakeVisionWriter("{}")).alt
    product = make_product(metal=["Paslanmaz Çelik", "Altın Kaplama"])  # even when the attributes have them
    problems = alt_problems(checker(), rules, product, GOOD_ALT.replace("sade ve zarif", f"{word} ve zarif"))
    assert any("must not mention" in p for p in problems), word


def test_a_gold_color_is_not_a_metal_claim():
    rules = service(FakeVisionWriter("{}")).alt
    assert not any("must not mention" in p for p in alt_problems(checker(), rules, make_product(), GOOD_ALT.replace("beyaz", "altın")))


def test_a_summary_with_a_clasp_or_metal_is_regenerated():
    writer = FakeVisionWriter(
        answer(["beyaz"], summary="Beyaz inci taneleri ve kilit detayı görünüyor.", a1=GOOD_ALT, a2=OTHER_ALT),
        answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT),
    )
    draft = service(writer).analyze(make_product())
    assert draft.visual_summary == SUMMARY and "must not mention kilit" in writer.calls[1][1]


def test_the_vision_prompt_forbids_clasp_and_metal():
    writer = FakeVisionWriter(answer(["beyaz"], a1=GOOD_ALT, a2=OTHER_ALT))
    service(writer).analyze(make_product())
    assert writer.calls[0][1].count("klips, kilit, kapama, çelik, altın renkli, altın kaplama") == 2  # alt and summary


def test_a_stored_summary_with_a_metal_word_counts_as_not_stored():
    product = make_product(eyla_generated=json.dumps({"visual_summary": "Çelik halkalı beyaz inci dizisi."}, ensure_ascii=False))
    assert service(FakeVisionWriter("{}")).stored(product).known_summary == ""


# --- 3. few-shot example selection --------------------------------------------------------------------

def intro_examples():
    return json.loads((CONFIG_DIR / "examples.json").read_text(encoding="utf-8"))["intro"]


def test_the_new_example_is_there_in_the_two_paragraph_format():
    (example,) = (e for e in intro_examples() if e["p1"] == NEW_EXAMPLE)
    assert example["p2"] == (
        "Doğanın bir armağanı olan incilerin form ve tonlarındaki küçük farklılıklar, bu tasarımı tamamen size özel kılar. ✨"
    )
    assert example["classes"] == ["pearl", "mixed"] and example["requires_name"] == ["iki sıra"]


@pytest.mark.parametrize("name", ["İki Sıra Tatlı Su İncisi Kolye", "İKİ SIRALI Tatlı Su İncisi Kolye"])
def test_the_new_example_is_selectable_for_a_pearl_necklace_with_iki_sira(name):
    assert NEW_EXAMPLE in build_generator().build_prompt(necklace(name))


def test_the_new_example_is_left_out_when_the_name_has_no_iki_sira():
    generator = build_generator()
    assert NEW_EXAMPLE not in generator.build_prompt(necklace("Tatlı Su İncisi Kolye"))
    report = "\n".join(generator.example_report(necklace("Tatlı Su İncisi Kolye")))
    assert "left out: the product name lacks iki sıra" in report


def test_the_new_example_passes_the_intro_guards_for_a_matching_name():
    generator, product = build_generator(), necklace("İki Sıra Tatlı Su İncisi Kolye")
    full = NEW_EXAMPLE + "\n\n" + next(e["p2"] for e in intro_examples() if e["p1"] == NEW_EXAMPLE)
    assert generator._intro_problems(product)(full) == []  # noqa: SLF001


def test_the_example_report_says_which_group_was_chosen_and_why():
    generator = build_generator()
    lines = generator.example_report(necklace("Tatlı Su İncisi Kolye"))
    text = "\n".join(lines)
    assert lines[0].startswith("material class: pearl")
    assert "intro: 1 of 5 examples used" in text
    assert "left out: material class pearl is not in ['stone']" in text
    assert "short description:" in text and "meta description:" in text


def test_the_report_names_non_worn_exclusions():
    keychain = necklace("Tatlı Su İncisi Anahtarlık", categories=["Anahtarlık"])
    text = "\n".join(build_generator().example_report(keychain))
    assert "left out" in text  # at least the stone examples


def test_examples_with_banned_phrases_or_the_listed_words_are_gone():
    generator = build_generator()
    for e in intro_examples():
        full = f"{e['p1']}\n\n{e['p2']}"
        assert generator.find_banned(full) == [], full
        for word in ("zarafet", "sofistike", "kusursuz", "stilinizi", "duruş"):
            assert word not in full.lower(), (word, full)


# --- 4. "materials ve ... kolye" in the short description ---------------------------------------------

BAD_VE = "Gerçek tatlı su incileri ve sarmal detaylı kolye, günlük kombinleri tamamlar. 🐚"
GOOD_LE = "Gerçek tatlı su incileriyle hazırlanan sarmal detaylı kolye, günlük kombinleri tamamlar. 🐚"


def short_issues(text, product=None):
    return short_generator(ShortWriter(GOOD_LE)).short_problems(product or short_product(), text)


def test_a_material_plural_joined_with_ve_is_rejected():
    assert any("'ve'" in p for p in short_issues(BAD_VE))
    assert not any("'ve'" in p for p in short_issues(GOOD_LE))


@pytest.mark.parametrize(
    "text",
    [
        "Gerçek tatlı su incileri ve sarmal kolye, günlük kombinleri tamamlar. 🐚",
        "Gerçek tatlı su inciler ve zarif kolye, günlük kombinleri tamamlar. 🐚",
        "GERÇEK TATLI SU İNCİLERİ VE SARMAL DETAYLI KOLYE, günlük kombinleri tamamlar. 🐚",
    ],
)
def test_the_ve_pattern_is_found_in_variants(text):
    assert any("'ve'" in p for p in short_issues(text))


@pytest.mark.parametrize(
    "text",
    [
        "Gerçek tatlı su incilerle ve sedefle hazırlanan kolye, günlük kombinleri tamamlar. 🐚",  # -le forms
        "Gerçek tatlı su incileri ve hematit taşlarıyla hazırlanan kolye, kombinleri tamamlar. 🐚",
        "Gerçek tatlı su incileriyle hazırlanan, sade ve şık kolye, günlük kombinleri tamamlar. 🐚",  # "ve" joins adjectives
    ],
)
def test_other_uses_of_ve_are_fine(text):
    assert not any("'ve'" in p for p in short_issues(text))


def test_the_short_is_regenerated_until_the_materials_are_joined_with_le():
    writer = ShortWriter(BAD_VE, GOOD_LE)
    draft = short_generator(writer).generate(short_product())
    assert len(writer.short_prompts) == 2 and "hazırlanan" in draft.short_description
    assert "'ve'" in writer.short_prompts[1].split("previous attempt")[1]


def test_the_short_prompt_states_the_rule():
    prompt = short_generator(ShortWriter(GOOD_LE)).build_short_prompt(short_product())
    assert "incileriyle ... kolye" in prompt
