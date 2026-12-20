"""Deterministic short descriptions: a template filled from the product's attributes. No LLM."""

import json
import re
from pathlib import Path
from typing import Any

from eyla.models import Product
from eyla.text import fold, lower_tr  # noqa: F401  (lower_tr is imported from here by other modules)


class UnsupportedProduct(Exception):
    """The product has a material or type the templates do not know; it is skipped, never guessed."""


def pearl_shapes_from_name(name: str, shape_words: list[str]) -> list[str]:
    """The shape words found in the product name, as whole words, case-insensitive (Turkish-aware),
    each once, in the order they appear in the name. The only source of pearl shape."""
    folded = fold(name)
    found: list[tuple[int, str]] = []
    for word in shape_words:
        if match := re.search(rf"(?<!\w){re.escape(fold(word))}(?!\w)", folded):
            found.append((match.start(), lower_tr(word)))
    return [word for _, word in sorted(found)]


def split_pearl_shapes(
    name: str, shape_words: list[str], pendant_words: list[str]
) -> tuple[list[str], list[str]]:
    """(shapes of the pearls, shapes of the pendant only), each in name order, without repeats.

    A shape word directly followed by a pendant word ("Barok Uçlu ...", "barok uç") describes the
    pendant alone. A shape that also appears elsewhere in the name counts for the pearls too.
    """
    folded = fold(name)
    pendant = "|".join(re.escape(fold(word)) for word in pendant_words)
    general: list[tuple[int, str]] = []
    on_pendant: list[tuple[int, str]] = []
    for word in shape_words:
        for match in re.finditer(rf"(?<!\w){re.escape(fold(word))}(?!\w)(\s+(?:{pendant})(?!\w))?", folded):
            (on_pendant if match.group(1) else general).append((match.start(), lower_tr(word)))
    order = lambda found: list(dict.fromkeys(word for _, word in sorted(found)))  # noqa: E731
    return order(general), order(on_pendant)


def capitalize_tr(text: str) -> str:
    if not text:
        return text
    first = {"i": "İ", "ı": "I"}.get(text[0], text[0].upper())
    return first + text[1:]


def _join(items: list[str]) -> str:
    """["a", "b", "c"] -> "a, b ve c"."""
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + " ve " + items[-1]


class ShortDescriptionBuilder:
    def __init__(self, config_path: Path) -> None:
        with config_path.open(encoding="utf-8") as f:
            self._cfg: dict[str, Any] = json.load(f)
        self._materials = {fold(term): (term, forms) for term, forms in self._cfg["materials"].items()}

    @property
    def symbol(self) -> str:
        return self._cfg["symbol"]

    @property
    def settings(self) -> dict[str, Any]:
        """The LLM short sentence settings: limits, praise adjectives, prompt rules, examples."""
        return self._cfg

    @property
    def type_priority(self) -> list[str]:
        return self._cfg["type_priority"]

    def product_type(self, product: Product) -> str:
        """"set" / "kolye" / "bileklik", from the category (a set wins over its parts)."""
        category = fold(" ".join(product.categories))
        for kind in self._cfg["type_priority"]:
            if kind in category:
                return kind
        raise UnsupportedProduct(f"unknown product type (categories: {', '.join(product.categories) or 'none'})")

    def material_terms(self) -> list[str]:
        """The word each known material goes by in a sentence, folded: "inci" for the pearl, else its name."""
        pearl = fold(self._cfg["pearl_term"])
        return ["inci" if folded == pearl else folded for folded in self._materials]

    def materials(self, product: Product) -> list[str]:
        """Canonical material terms: pearl first, then the others in attribute order."""
        if not product.stone_types:
            raise UnsupportedProduct("no material (tas-turu) set")
        terms = []
        for raw in product.stone_types:
            if fold(raw) not in self._materials:
                raise UnsupportedProduct(f'unknown material "{raw}"')
            terms.append(self._materials[fold(raw)][0])
        pearl = self._cfg["pearl_term"]
        return sorted(dict.fromkeys(terms), key=lambda t: t != pearl)  # stable: pearl first

    def material_class(self, product: Product) -> str:
        """"pearl", "stone" or "mixed", from stone_types. No materials at all counts as "pearl"
        (the original behaviour); an unknown material counts as a stone."""
        pearl = fold(self._cfg["pearl_term"])
        folded = [fold(raw) for raw in product.stone_types]
        has_pearl = pearl in folded
        has_stone = any(f != pearl for f in folded)
        if has_pearl and has_stone:
            return "mixed"
        return "stone" if has_stone else "pearl"

    def shapes(self, product: Product) -> list[str]:
        """Every shape word of the name, pendant shapes included (these become tags)."""
        return pearl_shapes_from_name(product.name, self._cfg["shape_words"])

    def split_shapes(self, product: Product) -> tuple[list[str], list[str]]:
        """(shapes of the pearls, shapes of the pendant only)."""
        return split_pearl_shapes(product.name, self._cfg["shape_words"], self._cfg["pendant_words"])

    def shape(self, product: Product) -> str:
        """The pearl shapes joined for a sentence ("barok ve oval"), or "". A pendant-only shape is left out."""
        return " ve ".join(self.split_shapes(product)[0])

    def material_phrase(self, product: Product) -> str:
        """The materials as one phrase for the prompt ("gerçek tatlı su incileri ve hematit taşları")."""
        shape = self.shape(product) if self._cfg["pearl_term"] in (terms := self.materials(product)) else ""
        return _join([self._form(term, "base", shape) for term in terms])

    def _form(self, term: str, form: str, shape: str) -> str:
        template = self._materials[fold(term)][1][form]
        return template.format(shape=f"{shape} " if shape else "", x=lower_tr(term))

    def _material_phrase(self, terms: list[str], last_form: str, shape: str) -> str:
        parts = [self._form(t, "base", shape) for t in terms[:-1]] + [self._form(terms[-1], last_form, shape)]
        return _join(parts)

    def eligible_templates(self, terms: list[str]) -> list[str]:
        templates = list(self._cfg["templates_any"])
        if terms == [self._cfg["pearl_term"]]:
            templates += self._cfg["templates_pearl_only"]
        return templates

    def build(self, product: Product) -> str:
        """The sentence (without the closing symbol). Raises UnsupportedProduct."""
        return self.build_with_id(product)[0]

    def build_with_id(self, product: Product) -> tuple[str, str]:
        """(sentence, template id) such as "any-2" or "pearl-0" (0-based position in its list)."""
        kind = self.product_type(product)
        terms = self.materials(product)
        shape = self.shape(product) if self._cfg["pearl_term"] in terms else ""
        templates = self.eligible_templates(terms)
        pairs = self._cfg["adjective_pairs"]
        index = product.id % len(templates)
        template = templates[index]
        any_count = len(self._cfg["templates_any"])
        template_id = f"any-{index}" if index < any_count else f"pearl-{index - any_count}"
        adjective = pairs[(product.id // len(templates)) % len(pairs)]
        sentence = template.format(
            mat_from=self._material_phrase(terms, "from", shape),
            mat_with=self._material_phrase(terms, "with", shape),
            shape=f"{shape} " if shape else "",
            type=kind, adj=adjective, **self._cfg["types"][kind],
        )
        return capitalize_tr(sentence), template_id
