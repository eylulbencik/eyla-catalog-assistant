"""Yoast SEO fields: the parts built by code, and the checks for the meta description.

The focus keyphrase and the SEO title come from code; only the meta description is written by
the LLM (see SuggestionGenerator).
"""

import difflib
import html
import json
import re
import unicodedata
from pathlib import Path
from typing import Any

from eyla.models import Product
from eyla.short_description import lower_tr

# Field name -> WooCommerce meta key. These are the only Yoast keys we ever read or write.
YOAST_KEYS = {
    "focus_keyphrase": "_yoast_wpseo_focuskw",
    "seo_title": "_yoast_wpseo_title",
    "meta_description": "_yoast_wpseo_metadesc",
}
CODE_FIELDS = ("focus_keyphrase", "seo_title")
CODE_PROVIDER = "code"

WORN = "worn"
NON_WORN = "non_worn"

_TRAILING_SEPARATORS = " -–—|&+,;:·/"


def _words(text: str) -> str:
    """Words only, Turkish-lowercased: what is left when punctuation and symbols are ignored."""
    return " ".join(re.findall(r"\w+", lower_tr(text)))


def is_emoji(char: str) -> bool:
    return unicodedata.category(char) == "So" or ord(char) >= 0x1F000 or char in "️⃣"


def clean_metadesc(text: str) -> str:
    """One line, without the quotes a model sometimes puts around its answer."""
    text = " ".join(text.split())
    if len(text) > 1 and text[0] in "\"“'" and text[-1] in "\"”'":
        text = text[1:-1].strip()
    return text


class SeoBuilder:
    def __init__(self, config_path: Path) -> None:
        with config_path.open(encoding="utf-8") as f:
            self._cfg: dict[str, Any] = json.load(f)

    @property
    def rules(self) -> list[str]:
        return self._cfg["metadesc"]["rules"]

    @property
    def banned(self) -> list[str]:
        """Phrases banned in the meta description only, on top of banned_phrases.json."""
        return self._cfg["metadesc"]["banned"]

    @property
    def pendant_rule(self) -> str:
        return self._cfg["metadesc"]["pendant_rule"]

    @property
    def examples(self) -> list[dict[str, Any]]:
        return self._cfg["metadesc"]["examples"]

    def product_type(self, product: Product, priority: list[str]) -> str | None:
        """The type mapped to the product's categories, or None.

        With several, the earliest in `priority` wins (a set over its parts); types not listed there
        come after, in config order.
        """
        owned = {lower_tr(c) for c in product.categories}
        kinds = [kind for category, kind in self._cfg["category_types"].items() if lower_tr(category) in owned]
        return min(kinds, key=lambda k: priority.index(k) if k in priority else len(priority), default=None)

    def kind(self, product: Product) -> str:
        """"worn" or "non_worn", from the category map; "non_worn" if any category says so, else "worn"."""
        owned = {lower_tr(c) for c in product.categories}
        kinds = {kind for category, kind in self._cfg.get("category_kinds", {}).items() if lower_tr(category) in owned}
        return NON_WORN if NON_WORN in kinds else WORN

    def title(self, name: str) -> str:
        """"<name> | <brand>"; a name that does not fit is cut at a word boundary, without ellipsis."""
        name = " ".join(html.unescape(name).split())
        suffix = f" | {self._cfg['brand']}"
        room = self._cfg["title_max"] - len(suffix)
        if len(name) > room:
            cut = name[: room + 1]
            cut = cut.rsplit(" ", 1)[0] if " " in cut else name[:room]
            name = cut.rstrip(_TRAILING_SEPARATORS)
        return name + suffix

    def metadesc_problems(self, text: str, keyphrase: str, short_sentence: str) -> list[str]:
        """Length, keyphrase (count and position), emoji, hashtag and copy checks. Banned phrases are the generator's job."""
        cfg = self._cfg["metadesc"]
        found = []
        if not cfg["min_chars"] <= len(text) <= cfg["max_chars"]:
            found.append(f"length is {len(text)} characters, must be {cfg['min_chars']}-{cfg['max_chars']}")
        starts = [
            m.start() for m in re.finditer(rf"(?<!\w){re.escape(lower_tr(keyphrase))}(?!\w)", lower_tr(text))
        ]
        if len(starts) != 1:
            found.append(f'the focus keyphrase "{keyphrase}" must appear exactly once, found {len(starts)}')
        if starts and starts[0] >= cfg["keyphrase_start_within"]:
            found.append(f"the focus keyphrase must start within the first {cfg['keyphrase_start_within']} characters")
        if any(is_emoji(char) for char in text):
            found.append("contains emoji")
        if "#" in text:
            found.append("contains a hashtag")
        new, short = _words(text), _words(short_sentence)
        if new and short and (
            short in new
            or new in short
            or difflib.SequenceMatcher(None, new, short, autojunk=False).ratio() >= cfg["max_similarity_to_short"]
        ):
            found.append("copies the short description")
        return found
