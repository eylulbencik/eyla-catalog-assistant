"""Product tags: built by code from the product's attributes (no LLM), resolved to WooCommerce ids on write."""

import json
from pathlib import Path
from typing import Any, Protocol

from eyla.models import Product
from eyla.short_description import lower_tr
from eyla.text import fold

TAGS_FIELD = "tags"
TAGS_PROVIDER = "code"


class TagClient(Protocol):
    def find_tag(self, name: str) -> int | None: ...
    def create_tag(self, name: str) -> int: ...


class TagBuilder:
    def __init__(self, config_path: Path) -> None:
        with config_path.open(encoding="utf-8") as f:
            self._cfg: dict[str, Any] = json.load(f)

    def build(self, product: Product, product_type: str | None, pearl_shapes: list[str]) -> list[str]:
        """Material tags (+ the pearl tag), product type, pearl shapes (from the name), metals: lowercase Turkish, no duplicates.

        Empty when the product already has tags: existing tags are never modified.
        """
        if product.tags:
            return []
        materials = [lower_tr(stone) for stone in product.stone_types]
        has_pearl = any(term in material for material in materials for term in self._cfg["pearl_terms"])
        candidates = [
            *materials,
            *([self._cfg["pearl_tag"]] if has_pearl else []),
            *([product_type] if product_type else []),
            *(lower_tr(shape) for shape in pearl_shapes),
            *(lower_tr(metal) for metal in product.metal),
        ]
        tags: dict[str, None] = {}
        for candidate in candidates:
            if name := " ".join(candidate.split()):
                tags.setdefault(name, None)
        return list(tags)[: self._cfg["max_tags"]]


def resolve_tag_ids(client: TagClient, names: list[str]) -> list[int]:
    """The id of each tag name; a missing tag is created. Only call this in write mode."""
    ids = []
    for name in names:
        tag_id = client.find_tag(name)
        ids.append(tag_id if tag_id is not None else client.create_tag(name))
    return ids


def same_tags(sent: list[str], stored: list[str]) -> bool:
    return {fold(t) for t in sent} == {fold(t) for t in stored}
