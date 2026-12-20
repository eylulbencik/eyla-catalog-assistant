"""The intro guards (no leading 'Bu', cliche phrases, craft-word limit) and vision facts in the text prompts."""

import json
from pathlib import Path

import pytest
from rich.console import Console
from test_autofill import FIXED_NOW, FakeClient, NullStore
from test_autofill import make_product as autofill_product

from eyla.autofill import run_autofill
from eyla.fallback import FallbackGenerator
from eyla.generator import SuggestionGenerator
from eyla.models import Product
from eyla.vision import VisionDraft

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
CLEAN = "Beyaz inci taneleri elde dizilmiş sade bir bileklik.\n\nHer incinin formu biraz farklıdır ✨"


class Writer:
    """Fake provider: scripted intros (the last repeats); records the prompt of every kind of text."""

    model = "test-model"

    def __init__(self, *intros: str) -> None:
        self.intros = list(intros) or [CLEAN]
        self.prompts: dict[str, list[str]] = {"intro": [], "short": [], "meta": []}

    def write_intro(self, product, prompt):
        kind = "short" if prompt.startswith("Write the short") else "meta" if prompt.startswith("Write the meta") else "intro"
        self.prompts[kind].append(prompt)
        if kind == "intro":
            return self.intros.pop(0) if len(self.intros) > 1 else self.intros[0]
        return "Sade bir tasarım."


def make_product(name="Tatlı Su İncisi Bileklik", **kw) -> Product:
    base = dict(
        id=1, name=name, status="draft", price=None, categories=["İnci Bileklik"], stone_types=["Tatlı Su İncisi"],
        metal=["Paslanmaz Çelik"], bracelet_sizes=["17 cm"], necklace_lengths=[], clasp_types=[],
        extension_chain=[], image_urls=[],
    )
    return Product(**{**base, **kw})


def build(writer) -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", writer,
        CONFIG_DIR / "examples.json",
    )


def intro_tries(*intros: str) -> tuple[Writer, str]:
    """(writer, final intro) after generating with the scripted intros."""
    writer = Writer(*intros)
    return writer, build(writer).generate(make_product()).intro


# --- the first word is never "Bu" ---------------------------------------------------------------------

@pytest.mark.parametrize("bad", ["Bu bileklik sade bir parça.", "bu bileklik sade.", "BU bileklik sade.", "  Bu parça sade."])
def test_an_intro_starting_with_bu_is_regenerated(bad):
    writer, intro = intro_tries(bad, CLEAN)
    assert len(writer.prompts["intro"]) == 2
    assert intro.startswith("Beyaz inci")
    assert "must not start with 'Bu'" in writer.prompts["intro"][1].split("previous attempt")[1]


def test_a_word_that_only_starts_with_bu_is_fine():
    writer, _ = intro_tries("Bugün de her gün de takılabilen sade bir bileklik.")
    assert len(writer.prompts["intro"]) == 1


def test_bu_inside_the_intro_is_fine():
    writer, _ = intro_tries("Elde dizilmiş, bu sade bileklik her güne uyar.")
    assert len(writer.prompts["intro"]) == 1


def test_an_intro_that_always_starts_with_bu_is_reported_after_the_retries():
    writer = Writer("Bu bileklik sade.")
    build(writer).generate(make_product())
    assert len(writer.prompts["intro"]) == 4  # first try + 3 regenerations


def test_the_prompt_no_longer_suggests_starting_with_bu():
    prompt = build(Writer()).build_prompt(make_product())
    assert "e.g. 'Bu bileklik'" not in prompt
    assert "never be 'Bu'" in prompt


def test_no_intro_example_starts_with_bu():
    generator = build(Writer())
    for example in json.loads((CONFIG_DIR / "examples.json").read_text(encoding="utf-8"))["intro"]:
        assert not example["p1"].lower().startswith("bu"), example["p1"]
        name = " ".join([*example.get("requires_name", []), "Tatlı Su İncisi Bileklik"])  # a name the example fits
        assert not generator._intro_problems(make_product(name))(example["p1"]), example["p1"]  # noqa: SLF001


# --- banned cliche phrases ----------------------------------------------------------------------------

PHRASES = ["estetik bir dokunuş", "stilinize", "zarif ve sade detaylarıyla"]


@pytest.mark.parametrize("phrase", PHRASES)
def test_new_cliche_phrases_are_banned(phrase):
    generator = build(Writer())
    assert ("cliche", phrase) in generator.find_banned(f"Bileklik {phrase} katar.")
    assert phrase in generator.build_prompt(make_product())


@pytest.mark.parametrize("phrase", PHRASES)
def test_an_intro_with_a_new_cliche_is_regenerated(phrase):
    writer, intro = intro_tries(f"Elde dizilmiş bir bileklik, {phrase} değer katar.", CLEAN)
    assert len(writer.prompts["intro"]) == 2 and intro.startswith("Beyaz inci")


def test_stilinizi_is_not_the_banned_stilinize():
    assert build(Writer()).find_banned("Stilinizi tamamlar.") == []


# --- at most one craft word ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "text",
    [
        "Elde özenle hazırlanan, tek tek dizilmiş bir bileklik.",
        "El emeğiyle ve özenle hazırlanan bir bileklik.",
        "Tek tek elde dizilmiş, el emeği taşıyan bir bileklik.",
        "Özenle seçilen taneler özenle dizildi.",
        "El emeğiyle hazırlandı; el emeği her taneye yansır.",
    ],
)
def test_two_craft_words_are_regenerated(text):
    writer, intro = intro_tries(text, CLEAN)
    assert len(writer.prompts["intro"]) == 2 and intro.startswith("Beyaz inci")
    assert "at most 1 of the craft words" in writer.prompts["intro"][1]


@pytest.mark.parametrize(
    "text",
    ["Elde özenle hazırlanan bir bileklik.", "El emeğiyle hazırlanan bir bileklik.", "Taneler tek tek dizildi.", "Sade bir bileklik."],
)
def test_one_or_no_craft_word_is_fine(text):
    writer, _ = intro_tries(text)
    assert len(writer.prompts["intro"]) == 1


def test_the_craft_limit_is_in_the_prompt():
    assert "Use at most ONE of these craft words" in build(Writer()).build_prompt(make_product())


# --- vision facts reach the prompts -------------------------------------------------------------------

VISION = VisionDraft(colors=["beyaz", "metalik"], visual_summary="Tek sıra beyaz inci taneleri ince bir telde dizilmiş.")


def generate_with(vision):
    writer = Writer()
    draft = build(writer).generate(make_product(), vision=vision)
    return writer, draft


def test_colors_and_summary_reach_the_intro_short_and_meta_prompts():
    writer, draft = generate_with(VISION)
    for kind in ("intro", "short", "meta"):
        prompt = writer.prompts[kind][0]
        assert "- colors: beyaz, metalik" in prompt, kind
        assert "- what is visible: Tek sıra beyaz inci taneleri ince bir telde dizilmiş." in prompt, kind
        assert "the only colors you may mention" in prompt, kind
    assert draft.vision == VISION


def test_the_intro_prompt_allows_the_seen_colors_instead_of_forbidding_all_colors():
    writer, _ = generate_with(VISION)
    prompt = writer.prompts["intro"][0]
    assert "You may mention only these colors, which are seen in the photos: beyaz, metalik" in prompt
    assert "unless that color word appears in the product title" not in prompt


def test_without_vision_the_prompts_carry_no_visual_facts_and_keep_the_color_ban():
    writer, draft = generate_with(None)
    for kind in ("intro", "short", "meta"):
        prompt = writer.prompts[kind][0]
        assert "what is visible" not in prompt and "- colors:" not in prompt, kind
        assert "do not mention any color or tone unless" in prompt, kind
    assert draft.vision is None


def test_a_summary_without_colors_still_reaches_the_prompt_and_keeps_the_color_ban():
    writer, _ = generate_with(VisionDraft(visual_summary="Tek sıra inci taneleri."))
    prompt = writer.prompts["intro"][0]
    assert "- what is visible: Tek sıra inci taneleri." in prompt and "- colors:" not in prompt
    assert "do not mention any color or tone unless" in prompt


def test_the_prompt_asks_for_what_is_visible_instead_of_praise():
    assert "instead of general praise" in build(Writer()).build_prompt(make_product())


# --- the pipeline runs the image step before the texts ------------------------------------------------

class OrderedVision:
    """Fake image step: records when it ran, answers with a fixed draft."""

    def __init__(self, events: list[str]) -> None:
        self.events = events

    def analyze(self, product, fresh=False):
        self.events.append("vision")
        return VISION


class OrderedWriter(Writer):
    def __init__(self, events: list[str]) -> None:
        super().__init__()
        self.events = events

    def write_intro(self, product, prompt):
        self.events.append("text")
        return super().write_intro(product, prompt)


def test_autofill_analyzes_the_images_before_writing_texts_and_passes_the_facts():
    events: list[str] = []
    writer = OrderedWriter(events)
    client = FakeClient([autofill_product(1)])
    run_autofill(
        client, FallbackGenerator([("fake", build(writer))]), NullStore(), write=False, limit=1,
        console=Console(record=True, width=200), missing_fields=lambda p: [], now=lambda: FIXED_NOW,
        vision=OrderedVision(events),
    )
    assert events[0] == "vision" and "text" in events
    assert events.count("vision") == 1
    assert "- what is visible: Tek sıra" in writer.prompts["intro"][0]
