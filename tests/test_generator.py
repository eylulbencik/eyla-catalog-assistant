from pathlib import Path

import pytest

from eyla.generator import FakeIntroWriter, SuggestionGenerator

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
