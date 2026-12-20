"""Previewed drafts saved to disk, so that `apply --write` writes what was shown."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, ValidationError

from eyla.generator import DescriptionDraft
from eyla.models import Product

# The product inputs a draft is built from, plus date_modified: any edit in the store changes it.
FINGERPRINT_FIELDS = (
    "name", "categories", "stone_types", "metal", "pearl_size", "stone_size",
    "bracelet_sizes", "necklace_lengths", "earring_lengths", "ring_sizes", "clasp_types", "extension_chain", "tags", "date_modified",
)


def fingerprint(product: Product) -> str:
    inputs = {name: getattr(product, name) for name in FINGERPRINT_FIELDS}
    return hashlib.sha256(json.dumps(inputs, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


class SavedDraft(BaseModel):
    draft: DescriptionDraft
    provider: str | None
    model: str | None
    created_at: datetime
    fingerprint: str
    fell_back: bool = False  # not written by the first provider in the chain


class DraftStore:
    """One JSON file per product; a new preview replaces the old one."""

    def __init__(self, directory: Path) -> None:
        self._directory = directory

    def path(self, product_id: int) -> Path:
        return self._directory / f"{product_id}.json"

    def save(
        self, product: Product, draft: DescriptionDraft, *,
        provider: str | None, model: str | None, created_at: datetime, fell_back: bool = False,
    ) -> None:
        saved = SavedDraft(
            draft=draft, provider=provider, model=model, created_at=created_at, fingerprint=fingerprint(product),
            fell_back=fell_back,
        )
        self._directory.mkdir(parents=True, exist_ok=True)
        self.path(product.id).write_text(saved.model_dump_json(indent=2), encoding="utf-8")

    def load(self, product: Product) -> SavedDraft | str:
        """The saved draft of this product as it is now, or why there is none to use."""
        try:
            saved = SavedDraft.model_validate_json(self.path(product.id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return f"No saved draft for #{product.id}"
        except (OSError, UnicodeDecodeError, ValidationError):
            return f"The saved draft for #{product.id} could not be read"
        if saved.fingerprint != fingerprint(product):
            return f"The saved draft is out of date: the product changed since {saved.created_at:%Y-%m-%d %H:%M} UTC"
        return saved

    def delete(self, product_id: int) -> None:
        self.path(product_id).unlink(missing_ok=True)
