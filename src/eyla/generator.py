import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from eyla.models import Product
from eyla.short_description import ShortDescriptionBuilder
from eyla.text import fold, size_range


class IntroWriter(Protocol):
    """Writes the intro paragraph of a product description."""

    def write_intro(self, product: Product, prompt: str) -> str: ...


class FakeIntroWriter:
    """Stand-in for the LLM: returns a fixed sentence, deliberately without the closing symbol."""

    def write_intro(self, product: Product, prompt: str) -> str:
        return "Doğanın her inciye verdiği farklı dokunuşla, günlük kullanıma uygun zarif bir tasarım."


MAX_REGENERATIONS = 3

# Turkish consonant softening: a final k, p, t or ç changes before a vowel suffix
# (şıklık -> şıklığı, renk -> rengi, kitap -> kitabı, kanat -> kanadı, ağaç -> ağacı).
_SOFTENED = {"k": "ğg", "p": "b", "t": "d", "ç": "c"}


class DescriptionDraft(BaseModel):
    """A generated description, ready for review before anything is written to the store."""

    model_config = ConfigDict(frozen=True)

    intro: str
    specs: list[str]
    full_text: str
    short_description: str
    short_template_id: str = ""  # which short_description.json template produced short_description
    banned_hits: list[tuple[str, str]]


def _load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


class SuggestionGenerator:
    """Builds a description draft from the template, the product's attributes and an intro writer."""

    def __init__(
        self,
        template_path: Path,
        banned_path: Path,
        intro_writer: IntroWriter,
        examples_path: Path | None = None,
        short_path: Path | None = None,
    ) -> None:
        self._template: dict[str, Any] = _load_json(template_path)
        self._examples: dict[str, list[Any]] = _load_json(examples_path) if examples_path else {}
        banned: dict[str, list[str]] = _load_json(banned_path)
        # "allowed" is not a banned group: it lists words that merely start like a banned phrase.
        self._allowed = tuple(fold(word) for word in banned.pop("allowed", []))
        self._banned = banned
        self._intro_writer = intro_writer
        self._short = ShortDescriptionBuilder(short_path or template_path.parent / "short_description.json")

    @property
    def model(self) -> str | None:
        """The model name of the intro writer, when it has one (fakes do not)."""
        return getattr(self._intro_writer, "model", None)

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

    def _example_lines(self, kind: str) -> list[str]:
        """Few-shot examples of one kind (only "intro" exists); empty when none are configured."""
        examples = self._examples.get(kind, [])
        if not examples:
            return []
        texts = [f"{e['p1']}\n\n{e['p2']}" if isinstance(e, dict) else e for e in examples]
        return [
            "",
            "Examples of the desired style (do not copy, write a new text for this product):",
            *(f"Example {n}:\n{text}" for n, text in enumerate(texts, 1)),
        ]

    def _fact_lines(self) -> list[str]:
        facts = self._template.get("production_facts", [])
        return ["", "Facts (never contradict):", *(f"- {fact}" for fact in facts)] if facts else []

    def _banned_lines(self, avoid: list[str] | None) -> list[str]:
        phrases = [phrase for group in self._banned.values() for phrase in group]
        lines = [
            "",
            "Do not use any of these words or phrases (or words that start with them): "
            + ", ".join(phrases),
        ]
        if avoid:
            lines.append(
                f"Your previous attempt was rejected: {'; '.join(avoid)}. Write a new one that fixes this."
            )
        return lines

    def _banned_phrases_in(self, text: str) -> list[str]:
        return sorted({phrase for _, phrase in self.find_banned(text)})

    def _write_checked(self, write: Callable[[list[str]], str], problems: Callable[[str], list[str]]) -> str:
        """Call the writer; if the text has problems, regenerate up to MAX_REGENERATIONS times.

        The problems are told to the model on the next try. Returns the last text even if it is
        still not clean, so the caller decides what to do with it.
        """
        avoid: list[str] = []
        text = ""
        for _ in range(1 + MAX_REGENERATIONS):
            text = write(avoid)
            avoid = problems(text)
            if not avoid:
                break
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
            *self._fact_lines(),
            *self._banned_lines(avoid),
            *self._example_lines("intro"),
            "",
            *self._product_lines(product),
        ]
        return "\n".join(lines)

    def craft_phrase(self, product: Product) -> str:
        """One craft phrase per product, chosen by id so the same product always gets the same one."""
        phrases = self._template["craft_phrases"]
        return phrases[product.id % len(phrases)]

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
        is agglutinative ("kusur" matches "kusurlu"). A phrase ending in k, p, t or ç also matches
        its softened stem ("zamansız şıklık" matches "zamansız şıklığı"). A match is ignored when
        the word it starts begins with an allowed entry ("kusursuz").
        """
        folded = fold(text)
        return [
            (group, phrase)
            for group, phrases in self._banned.items()
            for phrase in phrases
            if self._has_banned_match(folded, fold(phrase))
        ]

    @staticmethod
    def _stem_pattern(folded_phrase: str) -> str:
        """Regex alternatives for a phrase and its consonant-softened stem (bileklik -> bilekli[kğ])."""
        stems = [folded_phrase, *(folded_phrase[:-1] + c for c in _SOFTENED.get(folded_phrase[-1], ""))]
        return "|".join(re.escape(stem) for stem in stems)

    def _has_banned_match(self, folded_text: str, folded_phrase: str) -> bool:
        pattern = self._stem_pattern(folded_phrase)
        for match in re.finditer(rf"(?<!\w)(?:{pattern})", folded_text):
            word = re.match(r"\w*", folded_text[match.start():]).group()
            if not word.startswith(self._allowed):
                return True
        return False

    def generate(self, product: Product) -> DescriptionDraft:
        """Raises UnsupportedProduct (before any LLM call) when the short description cannot be built."""
        sentence, short_template_id = self._short.build_with_id(product)
        intro = self.ensure_ending(
            self._write_checked(
                lambda avoid: self._intro_writer.write_intro(product, self.build_prompt(product, avoid)),
                self._banned_phrases_in,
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

        short_description = "\n".join(
            line for line in (self.ensure_ending(sentence, self._short.symbol), self.build_short_specs(product)) if line
        )
        return DescriptionDraft(
            intro=intro,
            specs=specs,
            full_text=full_text,
            short_description=short_description,
            short_template_id=short_template_id,
            banned_hits=self.find_banned(f"{full_text}\n\n{short_description}"),
        )
