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
