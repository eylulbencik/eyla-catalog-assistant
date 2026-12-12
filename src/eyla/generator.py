import json
import re
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from eyla.models import Product
from eyla.text import fold


class IntroWriter(Protocol):
    """Writes the intro paragraph of a product description."""

    def write_intro(self, product: Product, prompt: str) -> str: ...


class FakeIntroWriter:
    """Stand-in for the LLM: returns a fixed sentence, deliberately without the closing symbol."""

    def write_intro(self, product: Product, prompt: str) -> str:
        return "Doğanın her inciye verdiği farklı dokunuşla, günlük kullanıma uygun zarif bir tasarım."


class DescriptionDraft(BaseModel):
    """A generated description, ready for review before anything is written to the store."""

    model_config = ConfigDict(frozen=True)

    intro: str
    specs: list[str]
    full_text: str
    banned_hits: list[tuple[str, str]]


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


class SuggestionGenerator:
    """Builds a description draft from the template, the product's attributes and an intro writer."""

    def __init__(self, template_path: Path, banned_path: Path, intro_writer: IntroWriter) -> None:
        self._template: dict[str, Any] = _load_json(template_path)
        banned: dict[str, list[str]] = _load_json(banned_path)
        # "allowed" is not a banned group: it lists words that merely start like a banned phrase.
        self._allowed = tuple(fold(word) for word in banned.pop("allowed", []))
        self._banned = banned
        self._intro_writer = intro_writer

    def build_prompt(self, product: Product) -> str:
        """The instruction the LLM will receive: intro rules plus the product's facts."""
        rules = self._template["intro_rules"]
        lines = [
            "Write the intro paragraph of a Turkish product description for a handmade jewelry piece.",
            "",
            "Rules:",
            *(f"- {key}: {value}" for key, value in rules.items()),
            "",
            "Stone meanings:",
            *(f"- {stone}: {meaning}" for stone, meaning in self._template["stone_meanings"].items()),
        ]
        if not self._template["stone_meanings"]:
            lines.append("- (none; do not mention stone meanings)")
        lines += ["", "Product:", f"- name: {product.name}"]
        for field in self._template["spec_labels"]:
            if values := getattr(product, field):
                lines.append(f"- {field}: {', '.join(values)}")
        return "\n".join(lines)

    def build_specs(self, product: Product) -> list[str]:
        """One "Label: value1, value2" line per non-empty field, in spec_labels order."""
        return [
            f"{label}: {', '.join(values)}"
            for field, label in self._template["spec_labels"].items()
            if (values := getattr(product, field))
        ]

    def ensure_ending(self, intro: str) -> str:
        """Append the required closing symbol if the intro does not already end with it."""
        symbol = self._template["intro_rules"]["must_end_with"]
        intro = intro.rstrip()
        return intro if intro.endswith(symbol) else f"{intro} {symbol}"

    def find_banned(self, text: str) -> list[tuple[str, str]]:
        """Return (group, phrase) for every banned phrase in the text, ignoring case.

        A phrase must start at a word boundary, but may be followed by suffixes, since Turkish
        is agglutinative ("kusur" matches "kusurlu"). A match is ignored when the word it starts
        begins with an allowed entry ("kusursuz").
        """
        folded = fold(text)
        return [
            (group, phrase)
            for group, phrases in self._banned.items()
            for phrase in phrases
            if self._has_banned_match(folded, fold(phrase))
        ]

    def _has_banned_match(self, folded_text: str, folded_phrase: str) -> bool:
        for match in re.finditer(rf"(?<!\w){re.escape(folded_phrase)}", folded_text):
            word = re.match(r"\w*", folded_text[match.start():]).group()
            if not word.startswith(self._allowed):
                return True
        return False

    def generate(self, product: Product) -> DescriptionDraft:
        intro = self.ensure_ending(self._intro_writer.write_intro(product, self.build_prompt(product)))
        specs = self.build_specs(product)
        fixed = self._template["fixed_text"]
        blocks = {
            "intro": intro,
            "specs": "\n".join(specs),
            "care": "\n".join([fixed["care_title"], *(f"• {line}" for line in fixed["care"])]),
            "packaging": fixed["packaging"],
            "styling_tip": fixed["styling_tip"],
            "shipping": fixed["shipping"],
        }
        ordered = [blocks[section["id"]] for section in self._template["sections"]]
        full_text = "\n\n".join(block for block in ordered if block)
        return DescriptionDraft(
            intro=intro, specs=specs, full_text=full_text, banned_hits=self.find_banned(full_text)
        )
