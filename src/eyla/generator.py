import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict

from eyla.edits import normalize
from eyla.models import Product
from eyla.seo import NON_WORN, YOAST_KEYS, SeoBuilder, clean_metadesc, is_emoji
from eyla.tags import TagBuilder
from eyla.short_description import ShortDescriptionBuilder, UnsupportedProduct, lower_tr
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


SHORT_LLM = "llm"  # the sentence was written by the provider that wrote the intro
SHORT_FALLBACK = "template-fallback"  # every try failed validation: the template sentence is used
SHORT_TEMPLATE = "template"  # old drafts: always from the template


class DescriptionDraft(BaseModel):
    """A generated description, ready for review before anything is written to the store."""

    model_config = ConfigDict(frozen=True)

    intro: str
    specs: list[str]
    full_text: str
    short_description: str
    short_template_id: str = ""  # which short_description.json template is (or would be) the sentence
    short_source: str = SHORT_TEMPLATE  # SHORT_LLM, SHORT_FALLBACK or SHORT_TEMPLATE (drafts saved before the LLM wrote it)
    banned_hits: list[tuple[str, str]]
    seo: dict[str, str] = {}  # Yoast field name -> value to write; only fields that are empty on the product
    seo_already_set: list[str] = []
    seo_warnings: list[str] = []
    tags: list[str] = []  # tag names to write; empty when the product already has tags
    tags_already_set: bool = False
    metadesc_prompt: str = ""  # the last meta description prompt sent to the model; "" when none was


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
        seo_path: Path | None = None,
        tags_path: Path | None = None,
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
        self._seo = SeoBuilder(seo_path or template_path.parent / "seo.json")
        self._tags = TagBuilder(tags_path or template_path.parent / "tags.json")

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
        if self.material_class(product) != "stone":
            shapes, pendant = self._short.split_shapes(product)
            if shapes:
                lines.append(f"- pearl shape (from the name): {', '.join(shapes)}")
            lines.extend(
                f"- Only the pendant is a {shape} pearl; the other pearls are not {shape}." for shape in pendant
            )
        return lines

    def pendant_shapes(self, product: Product) -> list[str]:
        """Shapes that apply only to the pendant (never for stone-only products)."""
        return [] if self.material_class(product) == "stone" else self._short.split_shapes(product)[1]

    @staticmethod
    def pendant_wording(shape: str) -> str:
        return f"{shape} inci uçlu"

    def _pendant_problems(self, product: Product, text: str) -> list[str]:
        """One problem per pendant shape the text does not mention ("barok" together with a "uç..." word)."""
        folded = fold(text)
        has_tip = re.search(r"(?<!\w)u[çc]\w*", folded) is not None
        return [
            f'the pendant shape is missing: write "{self.pendant_wording(shape)}"'
            for shape in self.pendant_shapes(product)
            if not (has_tip and re.search(rf"(?<!\w){re.escape(fold(shape))}", folded))
        ]

    def material_class(self, product: Product) -> str:
        """"pearl", "stone" or "mixed"."""
        return self._short.material_class(product)

    def product_kind(self, product: Product) -> str:
        """"worn" or "non_worn" (keychains, bag charms), from the category map in seo.json."""
        return self._seo.kind(product)

    def is_non_worn(self, product: Product) -> bool:
        return self.product_kind(product) == NON_WORN

    def _non_worn_words(self, product: Product) -> list[str]:
        """Body-placement words that a non-worn product's texts must not use; [] for worn products."""
        return self._template["non_worn"]["body_words"] if self.is_non_worn(product) else []

    def non_worn_rule(self, product: Product) -> str | None:
        """The prompt rule against body-placement words; None for worn products."""
        if not self.is_non_worn(product):
            return None
        cfg = self._template["non_worn"]
        return cfg["rule"].format(words=", ".join(cfg["body_words"]))

    def _body_free(self, product: Product, examples: list[Any], text_of: Callable[[Any], str]) -> list[Any]:
        """Examples without body-placement words when the product is not worn (they would contradict the rule)."""
        words = self._non_worn_words(product)
        return [e for e in examples if not any(self._has_banned_match(fold(text_of(e)), fold(w)) for w in words)]

    def _intro_rules(self, product: Product) -> dict[str, str]:
        """The intro rules for the product's material class: a null in the class rules removes a rule."""
        rules: dict[str, str | None] = {**self._template["intro_rules"]}
        rules.update(self._template.get("intro_class_rules", {}).get(self.material_class(product), {}))
        conditional = self._template["intro_conditional_rules"]
        if series := self.series_name(product):
            rules["series_name"] = conditional["series_name"].format(series=series)
        if structure := self.structure_words(product):
            rules["structure"] = conditional["structure"].format(structure=", ".join(structure))
        if not self._has_banned_match(lower_tr(product.name), "zincir"):
            rules["no_chain"] = conditional["no_chain"]
        if rule := self.non_worn_rule(product):
            rules["non_worn"] = rule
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
        """(group, phrase) for forbidden wording: the product's material rules, for a stone-only
        product any pearl wording, and structures its name does not mention. Matched like banned
        phrases (word start, suffixes allowed)."""
        folded = fold(text)
        found = [("wording", word) for word in self._non_worn_words(product) if self._has_banned_match(folded, fold(word))]
        found += [
            ("wording", phrase)
            for rule in self._material_wording(product).values()
            for phrase in rule["forbidden"]
            if self._has_banned_match(folded, fold(phrase))
        ]
        for phrase in self._template.get("class_forbidden", {}).get(self.material_class(product), []):
            if self._has_banned_match(folded, fold(phrase)):
                found.append(("wording", phrase))
        # lower_tr, not fold: fold turns the "I" of "SIRA" into a dotted "i".
        name, lowered = lower_tr(product.name), lower_tr(text)
        for phrase in self._template["structure_guard"]["phrases"]:
            if self._has_banned_match(lowered, phrase) and not self._has_banned_match(name, phrase):
                found.append(("wording", phrase))
        return found

    def _structure_rule(self) -> str:
        guard = self._template["structure_guard"]
        return guard["rule"].format(phrases=", ".join(f"'{phrase}'" for phrase in guard["phrases"]))

    def _intro_problems(self, product: Product) -> Callable[[str], list[str]]:
        def problems(text: str) -> list[str]:
            wording = sorted({phrase for _, phrase in self.find_wording_violations(product, text)})
            return self._banned_phrases_in(text) + [f"forbidden wording: {phrase}" for phrase in wording]

        return problems

    @staticmethod
    def _for_class(examples: list[Any], material_class: str) -> list[Any]:
        """An example is used only for the material classes in its "classes" list (default: all)."""
        return [
            e for e in examples
            if not isinstance(e, dict) or material_class in e.get("classes", ["pearl", "mixed", "stone"])
        ]

    @staticmethod
    def _example_block(header: str, texts: list[str]) -> list[str]:
        """The numbered examples under a header; empty when there are none."""
        if not texts:
            return []
        return ["", header, *(f"Example {n}:\n{text}" for n, text in enumerate(texts, 1))]

    def _example_lines(self, kind: str, material_class: str, product: Product) -> list[str]:
        """Few-shot examples of one kind from examples.json (only "intro" exists)."""
        examples = self._for_class(self._examples.get(kind, []), material_class)
        texts = [f"{e['p1']}\n\n{e['p2']}" if isinstance(e, dict) else e for e in examples]
        texts = self._body_free(product, texts, str)
        return self._example_block(
            "Examples of the desired style (do not copy, write a new text for this product):", texts
        )

    def _metadesc_example_lines(self, product: Product) -> list[str]:
        """All of them, whatever the material class: they set the tone, not the facts."""
        texts = [f"Focus keyphrase: {e['keyphrase']}\n{e['text']}" for e in self._seo.examples]
        texts = self._body_free(product, texts, str)
        return self._example_block(
            "Examples of the desired tone (do not copy them or their closing phrases, and take no facts "
            "such as shape, color, stones or sizing from them):",
            texts,
        )

    def _fact_lines(self) -> list[str]:
        facts = self._template.get("production_facts", [])
        return ["", "Facts (never contradict):", *(f"- {fact}" for fact in facts)] if facts else []

    def _banned_lines(self, avoid: list[str] | None, extra: list[str] | None = None) -> list[str]:
        phrases = [phrase for group in self._banned.values() for phrase in group] + (extra or [])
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
            f"- {self._structure_rule()}",
            *self._wording_lines(product),
            *self._fact_lines(),
            *self._banned_lines(avoid),
            *self._example_lines("intro", self.material_class(product), product),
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
        sizes = [
            size_range(o) for o in (product.bracelet_sizes, product.necklace_lengths, product.earring_lengths) if o
        ]
        if product.ring_sizes:  # ring sizes are numbers without a unit
            sizes.append(", ".join(product.ring_sizes))
        parts = [", ".join(product.stone_types), ", ".join(product.metal), " / ".join(sizes)]
        return " · ".join(part for part in parts if part)

    def build_specs(self, product: Product) -> list[str]:
        """One "Label: value1, value2" line per non-empty field, in spec_labels order."""
        return [
            f"{label}: {', '.join(values)}"
            for field, label in self._template["spec_labels"].items()
            if (values := getattr(product, field))
        ]

    def _care_lines(self, product: Product) -> list[str]:
        """The fixed care lines; a non-worn product skips those that mention wearing."""
        lines = self._template["fixed_text"]["care"]
        if not self.is_non_worn(product):
            return lines
        skip = self._template["non_worn"]["care_skip_words"]
        return [line for line in lines if not any(self._has_banned_match(fold(line), fold(w)) for w in skip)]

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

    def focus_keyphrase(self, product: Product) -> str | None:
        """"<main material> <product type>" in lowercase; None when no category is mapped to a type.

        The main material is the pearl term for mixed products (materials() puts it first).
        """
        if (kind := self._seo.product_type(product, self._short.type_priority)) is None:
            return None
        return lower_tr(f"{self._short.materials(product)[0]} {kind}")

    def build_tags(self, product: Product) -> list[str]:
        """Tags built by code; [] when the product already has tags. The type comes from seo.json's category map."""
        return self._tags.build(
            product, self._seo.product_type(product, self._short.type_priority), self._short.shapes(product)
        )

    def seo_title(self, product: Product) -> str:
        return self._seo.title(product.name)

    def metadesc_problems(self, product: Product, text: str, keyphrase: str, short_sentence: str) -> list[str]:
        wording = sorted({phrase for _, phrase in self.find_wording_violations(product, text)})
        folded = fold(text)
        return (
            self._seo.metadesc_problems(text, keyphrase, short_sentence)
            + self._banned_phrases_in(text)
            + [phrase for phrase in self._seo.banned if self._has_banned_match(folded, fold(phrase))]
            + [f"forbidden wording: {phrase}" for phrase in wording]
            + self._pendant_problems(product, text)
        )

    def build_metadesc_prompt(
        self, product: Product, keyphrase: str, short_sentence: str, avoid: list[str] | None = None
    ) -> str:
        return "\n".join([
            "Write the meta description (the Google search snippet) in Turkish for a handmade jewelry piece.",
            "Answer with the text only.",
            "",
            "Rules:",
            *(f"- {rule}" for rule in self._seo.rules),
            *(f"- {self._seo.pendant_rule.format(shape=shape)}" for shape in self.pendant_shapes(product)),
            *(f"- {rule}" for rule in [self.non_worn_rule(product)] if rule),
            f"- {self._structure_rule()}",
            f"- Focus keyphrase: {keyphrase}",
            *self._wording_lines(product),
            *self._fact_lines(),
            *self._banned_lines(avoid, self._seo.banned),
            *self._metadesc_example_lines(product),
            "",
            self._template["color_reminder"],
            "",
            f"Short description (do not copy): {short_sentence}",
            "",
            *self._product_lines(product),
        ])

    def _seo_fields(
        self, product: Product, short_sentence: str
    ) -> tuple[dict[str, str], list[str], list[str], str]:
        """(values to write, fields already set, warnings, last meta description prompt sent).

        Set fields are neither generated nor written.
        """
        already = [name for name in YOAST_KEYS if product.yoast.get(name, "").strip()]
        values: dict[str, str] = {}
        warnings: list[str] = []
        prompt = ""
        # A keyphrase already on the product wins: the meta description has to match it.
        keyphrase = product.yoast.get("focus_keyphrase", "").strip()
        reason = ""
        if not keyphrase:
            try:
                keyphrase = self.focus_keyphrase(product)
            except UnsupportedProduct as e:
                reason = str(e)
        if "focus_keyphrase" not in already:
            if keyphrase:
                values["focus_keyphrase"] = keyphrase
            else:
                reason = reason or (
                    "no product type in config/seo.json for categories: "
                    f"{', '.join(product.categories) or 'none'}"
                )
                warnings.append(f"focus keyphrase and meta description left out: {reason}")
        if "seo_title" not in already:
            values["seo_title"] = self.seo_title(product)
        if "meta_description" not in already and keyphrase:

            def problems(text: str) -> list[str]:
                return self.metadesc_problems(product, clean_metadesc(text), keyphrase, short_sentence)

            def write(avoid: list[str]) -> str:
                nonlocal prompt
                prompt = self.build_metadesc_prompt(product, keyphrase, short_sentence, avoid)
                return self._intro_writer.write_intro(product, prompt)

            text = clean_metadesc(self._write_checked(write, problems))
            if remaining := problems(text):
                warnings.append(f"meta description left out, still invalid after retries: {'; '.join(remaining)}")
            else:
                values["meta_description"] = text
        return values, already, warnings, prompt

    def _short_sentence(self, product: Product) -> str:
        """What a meta description must not copy: the stored short description's first line, else the
        template sentence, else nothing."""
        stored = normalize(re.split(r"<br\s*/?>|</p>|\n", product.short_description)[0])
        if stored:
            return stored
        try:
            return self._short.build(product)
        except UnsupportedProduct:
            return ""

    # --- short description sentence: written by the LLM, checked by code -----------------------------

    def _short_examples(self, material_class: str, product: Product) -> list[str]:
        examples = self._for_class(self._short.settings.get("examples", []), material_class)
        texts = self._body_free(product, [e["text"] if isinstance(e, dict) else e for e in examples], str)
        return self._example_block(
            "Examples of the desired style (do not copy, write a new sentence for this product):", texts
        )

    def build_short_prompt(self, product: Product, avoid: list[str] | None = None) -> str:
        """The instruction for the one-sentence short description, with the same facts as the intro."""
        cfg = self._short.settings
        pendant = self.pendant_shapes(product)
        facts = [
            "Facts for the sentence:",
            f"- product type: {self._short.product_type(product)}",
            f"- materials: {self._short.material_phrase(product)}",
            *(f"- series name: {series}" for series in [self.series_name(product)] if series),
            *(f"- pendant wording: {self.pendant_wording(shape)}" for shape in pendant),
        ]
        rules = [
            rule.format(
                max_chars=cfg["max_chars"], symbol=cfg["symbol"], max_praise=cfg["max_praise_adjectives"]
            )
            for rule in cfg["prompt_rules"]
        ]
        rules += [cfg["pendant_rule"].format(shape=shape) for shape in pendant]
        rules += [rule for rule in [self.non_worn_rule(product)] if rule]
        return "\n".join([
            "Write the short description sentence in Turkish for a handmade jewelry piece.",
            "",
            "Rules:",
            *(f"- {rule}" for rule in rules),
            f"- {self._structure_rule()}",
            *self._wording_lines(product),
            *self._fact_lines(),
            *self._banned_lines(avoid),
            *self._short_examples(self.material_class(product), product),
            "",
            self._template["color_reminder"],
            "",
            *facts,
            "",
            *self._product_lines(product),
        ])

    @staticmethod
    def _strip_closing(text: str) -> str:
        """The text without its trailing emoji and spaces."""
        text = text.rstrip()
        while text and (is_emoji(text[-1]) or text[-1].isspace() or text[-1] == "\u200d"):
            text = text[:-1]
        return text

    def short_problems(self, product: Product, text: str) -> list[str]:
        """Everything wrong with a written short sentence (the text as the model wrote it); [] = valid."""
        cfg = self._short.settings
        text = clean_metadesc(text)
        body = self._strip_closing(text)
        folded, problems = fold(body), []
        if not text or not is_emoji(text[-1]):
            problems.append("it must end with an emoji")
        if re.search(r"[.!?…]\s*\S", body) or "\n" in body:
            problems.append("it must be exactly one sentence")
        if len(self.ensure_ending(body, cfg["symbol"])) > cfg["max_chars"]:
            problems.append(f"it is longer than {cfg['max_chars']} characters")
        if re.match(r"\s*bu(?!\w)", lower_tr(body)):
            problems.append("it must not start with 'Bu'")
        main = self._short.materials(product)[0]
        needle = "inci" if fold(main) == fold(cfg["pearl_term"]) else fold(main)
        if needle not in folded:
            problems.append(f"it must name the material ({lower_tr(main)})")
        kind = self._short.product_type(product)
        if not re.search(rf"(?<!\w)(?:{self._stem_pattern(fold(kind))})", folded):
            problems.append(f"it must name the product type ({kind})")
        problems += self._pendant_problems(product, body)
        words = re.findall(r"\w+", lower_tr(body))
        if not words or not re.search(r"(?:[aeıioöuü]r|maz|mez)(?:lar|ler)?$", words[-1]) or "yor" in words[-1]:
            problems.append("the last word must be a verb in the simple present tense (geniş zaman), never -yor")
        problems += [f"banned phrase: {phrase}" for phrase in self._banned_phrases_in(body)]
        problems += [f"forbidden wording: {phrase}" for _, phrase in self.find_wording_violations(product, body)]
        spaced = f" {' '.join(words)} "
        praise = sum(spaced.count(f" {adjective} ") for adjective in cfg["praise_adjectives"])
        if praise > cfg["max_praise_adjectives"]:
            problems.append(f"use at most {cfg['max_praise_adjectives']} praise adjectives, found {praise}")
        return problems

    def _write_short(self, product: Product, template_sentence: str) -> tuple[str, str]:
        """(sentence without the closing emoji, source): the first valid sentence of at most `max_tries`
        tries from the intro's provider, else the template sentence."""
        avoid: list[str] = []
        for _ in range(self._short.settings["max_tries"]):
            text = clean_metadesc(
                self._intro_writer.write_intro(product, self.build_short_prompt(product, avoid))
            )
            avoid = self.short_problems(product, text)
            if not avoid:
                return self._strip_closing(text), SHORT_LLM
        return template_sentence, SHORT_FALLBACK

    def generate_seo(self, product: Product) -> DescriptionDraft:
        """Only the Yoast fields that are empty on the product; the draft carries no texts."""
        seo, already, warnings, prompt = self._seo_fields(product, self._short_sentence(product))
        return DescriptionDraft(
            intro="", specs=[], full_text="", short_description="", banned_hits=[],
            seo=seo, seo_already_set=already, seo_warnings=warnings, metadesc_prompt=prompt,
        )

    def generate(self, product: Product, *, with_seo: bool = True) -> DescriptionDraft:
        """Raises UnsupportedProduct (before any LLM call) when the short description cannot be built."""
        template_sentence, short_template_id = self._short.build_with_id(product)  # also the fallback
        intro = self.ensure_ending(
            self._write_checked(
                lambda avoid: self._intro_writer.write_intro(product, self.build_prompt(product, avoid)),
                self._intro_problems(product),
            )
        )
        sentence, short_source = self._write_short(product, template_sentence)
        specs = self.build_specs(product)
        fixed = self._template["fixed_text"]
        blocks = {
            "intro": intro,
            "stone_meanings": "\n".join(self.stone_meaning_lines(product)),
            "specs": "\n".join(specs),
            "care": "\n".join([fixed["care_title"], *(f"• {line}" for line in self._care_lines(product))]),
            "packaging": fixed["packaging"],
            "styling_tip": fixed["styling_tip"],
            "shipping": fixed["shipping"],
        }
        ordered = [blocks[section["id"]] for section in self._template["sections"]]
        full_text = "\n\n".join(block for block in ordered if block)

        short_description = "\n".join(
            line for line in (self.ensure_ending(sentence, self._short.symbol), self.build_short_specs(product)) if line
        )
        seo, seo_already_set, seo_warnings, metadesc_prompt = (
            self._seo_fields(product, sentence) if with_seo else ({}, [], [], "")
        )
        return DescriptionDraft(
            seo=seo,
            seo_already_set=seo_already_set,
            seo_warnings=seo_warnings,
            metadesc_prompt=metadesc_prompt,
            tags=self.build_tags(product),
            tags_already_set=bool(product.tags),
            intro=intro,
            specs=specs,
            full_text=full_text,
            short_description=short_description,
            short_template_id=short_template_id,
            short_source=short_source,
            banned_hits=[
                *self.find_banned(f"{full_text}\n\n{short_description}"),
                *self.find_wording_violations(product, intro),
            ],
        )
