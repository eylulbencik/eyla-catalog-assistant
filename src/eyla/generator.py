import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from eyla.models import Product
from eyla.text import fold, size_range


class IntroWriter(Protocol):
    """Writes the intro paragraph of a product description."""

    def write_intro(self, product: Product, prompt: str) -> str: ...

    def write_short(self, product: Product, prompt: str) -> str: ...


class FakeIntroWriter:
    """Stand-in for the LLM: returns a fixed sentence, deliberately without the closing symbol."""

    def write_intro(self, product: Product, prompt: str) -> str:
        return "Doğanın her inciye verdiği farklı dokunuşla, günlük kullanıma uygun zarif bir tasarım."

    def write_short(self, product: Product, prompt: str) -> str:
        return "Gerçek tatlı su incisiyle hazırlanan, günlük şıklığa zarif bir dokunuş."


MAX_REGENERATIONS = 3


class DescriptionDraft(BaseModel):
    """A generated description, ready for review before anything is written to the store."""

    model_config = ConfigDict(frozen=True)

    intro: str
    specs: list[str]
    full_text: str
    short_description: str
    short_too_long: bool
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

    def _stone_meaning_lines(self) -> list[str]:
        meanings = self._template["stone_meanings"]
        lines = [f"- {stone}: {meaning}" for stone, meaning in meanings.items()]
        return lines or ["- (none; do not mention stone meanings)"]

    def _product_lines(self, product: Product) -> list[str]:
        lines = ["Product:", f"- name: {product.name}"]
        for field in self._template["spec_labels"]:
            if values := getattr(product, field):
                lines.append(f"- {field}: {', '.join(values)}")
        return lines

    def _banned_lines(self, avoid: list[str] | None) -> list[str]:
        phrases = [phrase for group in self._banned.values() for phrase in group]
        lines = [
            "",
            "Do not use any of these words or phrases (or words that start with them): "
            + ", ".join(phrases),
        ]
        if avoid:
            lines.append(
                f"Your previous attempt used banned phrases ({', '.join(avoid)}). Rewrite it without them."
            )
        return lines

    def _write_checked(self, write: Callable[[list[str]], str]) -> str:
        """Call the writer; if the text has banned hits, regenerate up to MAX_REGENERATIONS times.

        Returns the last text even if it is still not clean, so the draft reports the hits.
        """
        avoid: list[str] = []
        text = ""
        for _ in range(1 + MAX_REGENERATIONS):
            text = write(avoid)
            hits = self.find_banned(text)
            if not hits:
                break
            avoid = sorted({phrase for _, phrase in hits})
        return text

    def build_prompt(self, product: Product, avoid: list[str] | None = None) -> str:
        """The instruction the LLM will receive: intro rules plus the product's facts."""
        rules = self._template["intro_rules"]
        lines = [
            "Write the intro paragraph of a Turkish product description for a handmade jewelry piece.",
            "",
            "Rules:",
            *(f"- {key}: {value}" for key, value in rules.items()),
            "",
            "Stone meanings:",
            *self._stone_meaning_lines(),
            *self._banned_lines(avoid),
            "",
            *self._product_lines(product),
        ]
        return "\n".join(lines)

    def craft_phrase(self, product: Product) -> str:
        """One craft phrase per product, chosen by id so the same product always gets the same one."""
        phrases = self._template["craft_phrases"]
        return phrases[product.id % len(phrases)]

    def build_short_prompt(
        self, product: Product, intro: str | None = None, avoid: list[str] | None = None
    ) -> str:
        """Prompt for the one-sentence short description (the spec line is added by code)."""
        short = self._template["short_description"]
        intro_rules = self._template["intro_rules"]
        rules = {
            **short["rules"],
            **{key: intro_rules[key] for key in short["inherited_intro_rules"]},
            "craft_phrase": f"Use this phrase naturally in the sentence (inflect it if needed): '{self.craft_phrase(product)}'.",
        }
        lines = [
            "Write the short description of a Turkish product listing for a handmade jewelry piece.",
            "",
            "Rules:",
            *(f"- {key}: {value}" for key, value in rules.items()),
            "",
            "Stone meanings:",
            *self._stone_meaning_lines(),
            *self._banned_lines(avoid),
            "",
            *self._product_lines(product),
        ]
        if intro:
            lines += ["", "Intro (do not reuse its words):", intro]
        return "\n".join(lines)

    def build_short_specs(self, product: Product) -> str:
        """"<stone> · <metal> · <size range>" from attributes; missing parts are skipped."""
        sizes = [size_range(o) for o in (product.bracelet_sizes, product.necklace_lengths) if o]
        parts = [", ".join(product.stone_types), ", ".join(product.metal), " / ".join(sizes)]
        return " · ".join(part for part in parts if part)

    def build_specs(self, product: Product) -> list[str]:
        """One "Label: value1, value2" line per non-empty field, in spec_labels order."""
        return [
            f"{label}: {', '.join(values)}"
            for field, label in self._template["spec_labels"].items()
            if (values := getattr(product, field))
        ]

    def ensure_ending(self, text: str, symbol: str | None = None) -> str:
        """Append the closing symbol (the intro's by default) if the text does not end with it."""
        symbol = symbol or self._template["intro_rules"]["must_end_with"]
        text = text.rstrip()
        return text if text.endswith(symbol) else f"{text} {symbol}"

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
        intro = self.ensure_ending(
            self._write_checked(
                lambda avoid: self._intro_writer.write_intro(product, self.build_prompt(product, avoid))
            )
        )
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

        short_cfg = self._template["short_description"]
        sentence = self.ensure_ending(
            self._write_checked(
                lambda avoid: self._intro_writer.write_short(
                    product, self.build_short_prompt(product, intro, avoid)
                )
            ),
            short_cfg["must_end_with"],
        )
        short_description = "\n".join(line for line in (sentence, self.build_short_specs(product)) if line)
        return DescriptionDraft(
            intro=intro,
            specs=specs,
            full_text=full_text,
            short_description=short_description,
            short_too_long=len(sentence) > short_cfg["max_chars"],
            banned_hits=self.find_banned(f"{full_text}\n\n{short_description}"),
        )
