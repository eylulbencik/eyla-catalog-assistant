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
        if "Tatlı Su İncisi" not in product.stone_types:  # no pearl wording for stone-only products
            return "Zarif tonları ve sade çizgisiyle, günlük kullanıma uygun bir tasarım."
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
        meanings_path: Path | None = None,
    ) -> None:
        self._template: dict[str, Any] = _load_json(template_path)
        self._examples: dict[str, list[Any]] = _load_json(examples_path) if examples_path else {}
        banned: dict[str, list[str]] = _load_json(banned_path)
        # "allowed" is not a banned group: it lists words that merely start like a banned phrase.
        self._allowed = tuple(fold(word) for word in banned.pop("allowed", []))
        # "false_craft_design" is a pattern, not a phrase group: "tasarla" with stones or pearls as its object.
        self._design = self._design_pattern(banned.pop("false_craft_design", None))
        self._banned = banned
        self._intro_writer = intro_writer
        self._short = ShortDescriptionBuilder(short_path or template_path.parent / "short_description.json")
        self._meanings: dict[str, Any] = _load_json(meanings_path or template_path.parent / "stone_meanings.json")

    @property
    def model(self) -> str | None:
        """The model name of the intro writer, when it has one (fakes do not)."""
        return getattr(self._intro_writer, "model", None)

    def stone_meaning_lines(self, product: Product) -> list[str]:
        """Fixed meaning line per stone in stone_types (pearls and stones without an entry are skipped).

        The LLM never writes these: the text comes only from stone_meanings.json.
        """
        known = {fold(stone): stone for stone in self._meanings["meanings"]}
        stones = dict.fromkeys(known[f] for raw in product.stone_types if (f := fold(raw)) in known)
        return [
            self._meanings["format"].format(
                label=self._meanings["labels"].get(stone, self._meanings["default_label"]),
                stone=stone,
                meaning=self._meanings["meanings"][stone],
            )
            for stone in stones
        ]

    def _product_lines(self, product: Product) -> list[str]:
        lines = ["Product:", f"- name: {product.name}"]
        for field in self._template["spec_labels"]:
            if values := getattr(product, field):
                lines.append(f"- {field}: {', '.join(values)}")
        return lines

    def material_class(self, product: Product) -> str:
        """"pearl", "stone" or "mixed"."""
        return self._short.material_class(product)

    def _intro_rules(self, product: Product) -> dict[str, str]:
        """The intro rules for the product's material class: a null in the class rules removes a rule."""
        rules: dict[str, str | None] = {**self._template["intro_rules"]}
        rules.update(self._template.get("intro_class_rules", {}).get(self.material_class(product), {}))
        conditional = self._template["intro_conditional_rules"]
        if series := self.series_name(product):
            rules["series_name"] = conditional["series_name"].format(series=series)
        if structure := self.structure_words(product):
            rules["structure"] = conditional["structure"].format(structure=", ".join(structure))
        return {key: value for key, value in rules.items() if value is not None}

    @staticmethod
    def series_name(product: Product) -> str:
        """"Eylora Serisi" from a title like "Eylora Serisi Bileklik"; "" when there is none."""
        match = re.search(r"(?<!\w)\w+\s+Serisi(?!\w)", product.name, flags=re.IGNORECASE)
        return match.group() if match else ""

    def structure_words(self, product: Product) -> list[str]:
        """Structure keywords (set, ikili, çift sıra, kolye & bileklik) found in the product title."""
        title = fold(product.name)
        return [
            word
            for word in self._template.get("structure_keywords", [])
            if re.search(rf"(?<!\w){r'\s*'.join(map(re.escape, fold(word).split()))}", title)
        ]

    def _material_wording(self, product: Product) -> dict[str, dict[str, Any]]:
        """Wording rules of the materials this product is made of."""
        owned = {fold(raw) for raw in product.stone_types}
        return {m: r for m, r in self._template.get("material_wording", {}).items() if fold(m) in owned}

    def _wording_lines(self, product: Product) -> list[str]:
        rules = self._material_wording(product)
        return ["", "Material wording:", *(f"- {m}: {r['rule']}" for m, r in rules.items())] if rules else []

    def find_wording_violations(self, product: Product, text: str) -> list[tuple[str, str]]:
        """(group, phrase) for forbidden wording: the product's material rules, and for a stone-only
        product any pearl wording. Matched like banned phrases (word start, suffixes allowed)."""
        folded = fold(text)
        found = [
            ("wording", phrase)
            for rule in self._material_wording(product).values()
            for phrase in rule["forbidden"]
            if self._has_banned_match(folded, fold(phrase))
        ]
        for phrase in self._template.get("class_forbidden", {}).get(self.material_class(product), []):
            if self._has_banned_match(folded, fold(phrase)):
                found.append(("wording", phrase))
        return found

    def _intro_problems(self, product: Product) -> Callable[[str], list[str]]:
        def problems(text: str) -> list[str]:
            wording = sorted({phrase for _, phrase in self.find_wording_violations(product, text)})
            return self._banned_phrases_in(text) + [f"forbidden wording: {phrase}" for phrase in wording]

        return problems

    def _example_lines(self, kind: str, material_class: str) -> list[str]:
        """Few-shot examples of one kind (only "intro" exists) for a material class: an example is
        used only for the classes in its "classes" list. Empty when none match."""
        examples = [
            e for e in self._examples.get(kind, [])
            if not isinstance(e, dict) or material_class in e.get("classes", ["pearl", "mixed", "stone"])
        ]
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
        rules = self._intro_rules(product)
        lines = [
            "Write the intro paragraph of a Turkish product description for a handmade jewelry piece.",
            "",
            "Rules:",
            *(f"- {key}: {value}" for key, value in rules.items()),
            *self._wording_lines(product),
            *self._fact_lines(),
            *self._banned_lines(avoid),
            *self._example_lines("intro", self.material_class(product)),
            "",
            self._template["color_reminder"],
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
        """End the text with the closing symbol (the intro's by default), preceded by exactly one space."""
        symbol = symbol or self._template["intro_rules"]["must_end_with"]
        text = text.rstrip().removesuffix(symbol).rstrip()
        return f"{text} {symbol}" if text else symbol

    def find_banned(self, text: str) -> list[tuple[str, str]]:
        """Return (group, phrase) for every banned phrase in the text, ignoring case.

        A phrase must start at a word boundary, but may be followed by suffixes, since Turkish
        is agglutinative ("kusur" matches "kusurlu"). A phrase ending in k, p, t or ç also matches
        its softened stem ("zamansız şıklık" matches "zamansız şıklığı"). A match is ignored when
        the word it starts begins with an allowed entry ("kusursuz").
        """
        folded = fold(text)
        found = [
            (group, phrase)
            for group, phrases in self._banned.items()
            for phrase in phrases
            if self._has_banned_match(folded, fold(phrase))
        ]
        if self._design:
            found += [("false_craft", match.group()) for match in self._design.finditer(folded)]
        return found

    @staticmethod
    def _design_pattern(cfg: dict[str, Any] | None) -> re.Pattern[str] | None:
        """<material word in the accusative> (up to N words) <any form of the verb>, on folded text.

        The object noun may carry -lar/-ler, a possessive -ın/-in/-un/-ün and the accusative -ı/-i/-u/-ü
        (taşları, taşlarını, incileri, inciyi); the genitive (taşlarının) and the instrumental
        (taşlarıyla) are not objects, and "tasarım" is not the verb, so "bu tasarım" stays allowed.
        """
        if not cfg:
            return None
        objects = "|".join(re.escape(fold(o)) for o in cfg["objects"])
        verb = re.escape(fold(cfg["verb"]))
        return re.compile(
            rf"(?<!\w)(?:{objects})(?:lar|ler)?(?:[ıiuü]n)?(?:[ıiuü]|y[ıi])(?!\w)\s+(?:\w+\s+){{0,{cfg['max_words_between']}}}{verb}\w*"
        )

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
                self._intro_problems(product),
            )
        )
        specs = self.build_specs(product)
        fixed = self._template["fixed_text"]
        blocks = {
            "intro": intro,
            "stone_meanings": "\n".join(self.stone_meaning_lines(product)),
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
            banned_hits=[
                *self.find_banned(f"{full_text}\n\n{short_description}"),
                *self.find_wording_violations(product, intro),
            ],
        )
