"""How much did a human change the generated texts? Pure functions: no network, no I/O."""

import difflib
import html
import json
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from statistics import fmean
from typing import Any

from eyla.models import Product
from eyla.seo import YOAST_KEYS

MARKER_KEY = "_eyla_generated"
TEXT_FIELDS = ("description", "short_description")  # missing only in markers written by `eyla seo`
FIELDS = (*TEXT_FIELDS, *YOAST_KEYS)  # Yoast fields only when the marker recorded them
UNKNOWN_PROVIDER = "unknown"
LEGACY_PROVIDER = "unknown-legacy"  # short_description of old markers: one provider was stored for all fields

_BLOCK_TAG = re.compile(r"</?(?:p|br|div|li|ul|ol|h[1-6])\b[^>]*>", re.IGNORECASE)
_TAG = re.compile(r"<[^>]*>")


def normalize(text: str) -> str:
    """Strip HTML tags (block tags act as spaces), unescape entities, collapse whitespace."""
    text = _TAG.sub("", _BLOCK_TAG.sub(" ", text))
    return " ".join(html.unescape(text).split())


def word_diff(old: str, new: str) -> list[tuple[str, str]]:
    """Word-level diff of two normalized texts: [(kind, text)], kind in equal / removed / added."""
    a, b = old.split(), new.split()
    segments: list[tuple[str, str]] = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if tag == "equal":
            segments.append(("equal", " ".join(a[i1:i2])))
            continue
        if i2 > i1:
            segments.append(("removed", " ".join(a[i1:i2])))
        if j2 > j1:
            segments.append(("added", " ".join(b[j1:j2])))
    return segments


@dataclass(frozen=True)
class FieldEdit:
    similarity: float
    edit_rate: float
    unchanged: bool
    words_added: int
    words_removed: int
    provider: str = ""
    model: str = ""


def compare_field(generated: str, current: str) -> FieldEdit:
    """Compare the generated text with the current one, after normalizing both."""
    old, new = normalize(generated), normalize(current)
    similarity = difflib.SequenceMatcher(None, old, new, autojunk=False).ratio()
    segments = word_diff(old, new)
    return FieldEdit(
        similarity=similarity,
        edit_rate=1 - similarity,
        unchanged=old == new,
        words_added=sum(len(t.split()) for k, t in segments if k == "added"),
        words_removed=sum(len(t.split()) for k, t in segments if k == "removed"),
    )


@dataclass(frozen=True)
class ProductEdit:
    id: int
    name: str
    status: str
    generated_at: str
    fields: dict[str, FieldEdit]

    @property
    def unchanged(self) -> bool:
        return all(f.unchanged for f in self.fields.values())


def parse_marker(raw: str) -> dict[str, Any] | None:
    """The marker's JSON object, or None when it is not one.

    Keeps string values, plus `fields` ({field: {"provider": str, "model": str}}) when it is well formed.
    """
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    marker: dict[str, Any] = {k: v for k, v in data.items() if isinstance(v, str)}
    if isinstance(data.get("fields"), dict):
        marker["fields"] = {
            name: {k: v for k, v in info.items() if isinstance(v, str)}
            for name, info in data["fields"].items() if isinstance(info, dict)
        }
    return marker


def field_sources(marker: dict[str, Any]) -> dict[str, tuple[str, str]]:
    """(provider, model) per field. Old markers hold one provider for everything: it is kept for the
    description, and the short description (a template, whatever the marker says) is `unknown-legacy`.

    Otherwise a field is listed only when the marker holds it."""
    if "fields" in marker:
        return {
            f: (marker["fields"].get(f, {}).get("provider") or UNKNOWN_PROVIDER, marker["fields"].get(f, {}).get("model", ""))
            for f in FIELDS
            if f in marker
        }
    return {
        "description": (marker.get("provider") or UNKNOWN_PROVIDER, marker.get("model", "")),
        "short_description": (LEGACY_PROVIDER, ""),
    }


def current_texts(product: Product) -> dict[str, str]:
    """What the store holds now, per field."""
    return {
        "description": product.description,
        "short_description": product.short_description,
        **{f: product.yoast.get(f, "") for f in YOAST_KEYS},
    }


def analyze_product(product: Product) -> ProductEdit | None:
    """Edit metrics for one product, or None when it has no readable `_eyla_generated` marker."""
    if product.eyla_generated is None or (marker := parse_marker(product.eyla_generated)) is None:
        return None
    current = current_texts(product)
    sources = field_sources(marker)
    return ProductEdit(
        id=product.id, name=product.name, status=product.status,
        generated_at=marker.get("generated_at", ""),
        fields={
            f: replace(compare_field(marker.get(f, ""), current[f]), provider=provider, model=model)
            for f, (provider, model) in sources.items()
        },
    )


@dataclass(frozen=True)
class Summary:
    count: int
    unchanged_pct: float  # products with every field unchanged
    avg_edit_rate: dict[str, float | None]  # None: no product has that field


def summarize(edits: list[ProductEdit]) -> Summary:
    if not edits:
        return Summary(0, 0.0, {f: 0.0 for f in FIELDS})
    return Summary(
        count=len(edits),
        unchanged_pct=100 * sum(e.unchanged for e in edits) / len(edits),
        avg_edit_rate={
            f: fmean(rates) if (rates := [e.fields[f].edit_rate for e in edits if f in e.fields]) else None
            for f in FIELDS
        },
    )


@dataclass(frozen=True)
class FieldSummary:
    count: int
    unchanged_pct: float
    avg_edit_rate: float


def summarize_by_field_provider(edits: list[ProductEdit]) -> dict[tuple[str, str], FieldSummary]:
    """One row per (field, provider), in field order and then provider name."""
    groups: dict[tuple[str, str], list[FieldEdit]] = defaultdict(list)
    for e in edits:
        for f, edit in e.fields.items():
            groups[(f, edit.provider)].append(edit)
    return {
        key: FieldSummary(
            count=len(group),
            unchanged_pct=100 * sum(x.unchanged for x in group) / len(group),
            avg_edit_rate=fmean(x.edit_rate for x in group),
        )
        for key, group in sorted(groups.items(), key=lambda kv: (FIELDS.index(kv[0][0]), kv[0][1]))
    }


CSV_COLUMNS = [
    "id", "name", "status", "generated_at",
    *(
        f"{f}_{m}" for f in FIELDS
        for m in ("provider", "model", "similarity", "edit_rate", "unchanged", "words_added", "words_removed")
    ),
]


def csv_row(e: ProductEdit) -> dict[str, object]:
    row: dict[str, object] = {"id": e.id, "name": e.name, "status": e.status, "generated_at": e.generated_at}
    for f, edit in e.fields.items():
        row |= {
            f"{f}_provider": edit.provider, f"{f}_model": edit.model,
            f"{f}_similarity": round(edit.similarity, 4), f"{f}_edit_rate": round(edit.edit_rate, 4),
            f"{f}_unchanged": edit.unchanged,
            f"{f}_words_added": edit.words_added, f"{f}_words_removed": edit.words_removed,
        }
    return row
