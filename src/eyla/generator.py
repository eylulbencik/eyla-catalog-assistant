import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from eyla.models import Product
from eyla.retry import WriterError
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
        return "sade ve zarif duruşuyla gerçek tatlı su incisinden"


MAX_REGENERATIONS = 3

# Turkish consonant softening: a final k, p, t or ç changes before a vowel suffix
# (şıklık -> şıklığı, renk -> rengi, kitap -> kitabı, kanat -> kanadı, ağaç -> ağacı).
_SOFTENED = {"k": "ğg", "p": "b", "t": "d", "ç": "c"}


class RejectedOutput(WriterError):
    """The model kept returning text that breaks the rules, even after regenerating."""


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

    def __init__(
        self,
        template_path: Path,
        banned_path: Path,
        intro_writer: IntroWriter,
        examples_path: Path | None = None,
    ) -> None:
        self._template: dict[str, Any] = _load_json(template_path)
        self._examples: dict[str, list[Any]] = _load_json(examples_path) if examples_path else {}
        banned: dict[str, list[str]] = _load_json(banned_path)
        # "allowed" is not a banned group: it lists words that merely start like a banned phrase.
        self._allowed = tuple(fold(word) for word in banned.pop("allowed", []))
        self._banned = banned
        self._intro_writer = intro_writer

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
        """Few-shot examples of one kind ("intro" or "short"); empty when none are configured."""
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

    def opener(self, product: Product) -> str:
        """"Bu bileklik" / "Bu kolye" / "Bu set", from the category (a set wins over its parts)."""
        short = self._template["short_description"]
        category = fold(" ".join(product.categories))
        for keyword, opener in short["openers"]:
            if keyword in category:
                return opener
        return short["default_opener"]

    @staticmethod
    def _clean_middle(text: str) -> str:
        """Trim quotes, trailing punctuation and line breaks; start with a lowercase letter."""
        text = " ".join(text.split()).strip("\"'“”‘’«» ").rstrip(".,;:! ").strip()
        if text:
            text = {"I": "ı", "İ": "i"}.get(text[0], text[0].lower()) + text[1:]
        return text

    def middle_problems(self, middle: str) -> list[str]:
        """Why a middle part must be rejected (empty list = fine)."""
        rules = self._template["short_description"]["middle"]
        folded = fold(middle)
        problems = []
        if not middle:
            problems.append("empty")
        if len(middle) > rules["max_chars"]:
            problems.append(f"over {rules['max_chars']} characters ({len(middle)})")
        for ending in rules["reject_endings"]:
            if folded.endswith(ending):
                problems.append(f"ends like a verb (-{ending})")
                break
        for word in rules["reject_words"]:
            if re.search(rf"(?<!\w){re.escape(word)}(?!\w)", folded):
                problems.append(f'contains the word "{word}"')
        for part in rules["reject_substrings"]:
            if part in folded:
                problems.append(f'contains "{part}"')
        return problems

    def _short_problems(self, middle: str) -> list[str]:
        return self.middle_problems(middle) + [f"banned phrase {p}" for p in self._banned_phrases_in(middle)]

    def build_short_prompt(
        self, product: Product, intro: str | None = None, avoid: list[str] | None = None
    ) -> str:
        """Prompt for the middle part of the short sentence; the rest is assembled by code."""
        short = self._template["short_description"]
        intro_rules = self._template["intro_rules"]
        rules = {
            **short["rules"],
            **{key: intro_rules[key] for key in short["inherited_intro_rules"]},
        }
        frame = f'"{self.opener(product)}, <YOUR PART> {self.craft_phrase(product)}. {short["must_end_with"]}"'
        lines = [
            "Write only the middle part of a short Turkish product description for a handmade jewelry piece.",
            f"The code will build the final sentence like this: {frame}",
            "",
            "Rules:",
            *(f"- {key}: {value}" for key, value in rules.items()),
            "",
            "Stone meanings:",
            *self._stone_meaning_lines(),
            *self._fact_lines(),
            *self._banned_lines(avoid),
            *self._example_lines("short"),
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

    def _has_banned_match(self, folded_text: str, folded_phrase: str) -> bool:
        stems = [folded_phrase, *(folded_phrase[:-1] + c for c in _SOFTENED.get(folded_phrase[-1], ""))]
        pattern = "|".join(re.escape(stem) for stem in stems)
        for match in re.finditer(rf"(?<!\w)(?:{pattern})", folded_text):
            word = re.match(r"\w*", folded_text[match.start():]).group()
            if not word.startswith(self._allowed):
                return True
        return False

    def generate(self, product: Product) -> DescriptionDraft:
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

        short_cfg = self._template["short_description"]
        middle = self._write_checked(
            lambda avoid: self._clean_middle(
                self._intro_writer.write_short(product, self.build_short_prompt(product, intro, avoid))
            ),
            self._short_problems,
        )
        if rule_problems := self.middle_problems(middle):
            raise RejectedOutput(
                f"short description part rejected after {MAX_REGENERATIONS} regenerations: "
                + "; ".join(rule_problems)
            )
        sentence = self.ensure_ending(
            f"{self.opener(product)}, {middle} {self.craft_phrase(product)}.", short_cfg["must_end_with"]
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
