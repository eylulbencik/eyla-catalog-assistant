"""How much did a human change the generated texts? Pure functions: no network, no I/O."""

import difflib
import html
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from statistics import fmean

from eyla.models import Product

MARKER_KEY = "_eyla_generated"
FIELDS = ("description", "short_description")
UNKNOWN_PROVIDER = "unknown"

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
    provider: str
    model: str
    generated_at: str
    fields: dict[str, FieldEdit]

    @property
    def unchanged(self) -> bool:
        return all(f.unchanged for f in self.fields.values())


def parse_marker(raw: str) -> dict[str, str] | None:
    """The marker's JSON object with string values, or None when it is not one."""
    try:
        data = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    return {k: v for k, v in data.items() if isinstance(v, str)}


def analyze_product(product: Product) -> ProductEdit | None:
    """Edit metrics for one product, or None when it has no readable `_eyla_generated` marker."""
    if product.eyla_generated is None or (marker := parse_marker(product.eyla_generated)) is None:
        return None
    current = {"description": product.description, "short_description": product.short_description}
    return ProductEdit(
        id=product.id, name=product.name, status=product.status,
        provider=marker.get("provider") or UNKNOWN_PROVIDER,
        model=marker.get("model", ""), generated_at=marker.get("generated_at", ""),
        fields={f: compare_field(marker.get(f, ""), current[f]) for f in FIELDS},
    )


@dataclass(frozen=True)
class Summary:
    count: int
    unchanged_pct: float  # products with both fields unchanged
    avg_edit_rate: dict[str, float]


def summarize(edits: list[ProductEdit]) -> Summary:
    if not edits:
        return Summary(0, 0.0, {f: 0.0 for f in FIELDS})
    return Summary(
        count=len(edits),
        unchanged_pct=100 * sum(e.unchanged for e in edits) / len(edits),
        avg_edit_rate={f: fmean(e.fields[f].edit_rate for e in edits) for f in FIELDS},
    )


def summarize_by_provider(edits: list[ProductEdit]) -> dict[str, Summary]:
    groups: dict[str, list[ProductEdit]] = defaultdict(list)
    for e in edits:
        groups[e.provider].append(e)
    return {provider: summarize(group) for provider, group in sorted(groups.items())}


CSV_COLUMNS = [
    "id", "name", "status", "provider", "model", "generated_at",
    *(f"{f}_{m}" for f in FIELDS for m in ("similarity", "edit_rate", "unchanged", "words_added", "words_removed")),
]


def csv_row(e: ProductEdit) -> dict[str, object]:
    row: dict[str, object] = {
        "id": e.id, "name": e.name, "status": e.status, "provider": e.provider,
        "model": e.model, "generated_at": e.generated_at,
    }
    for f, edit in e.fields.items():
        row |= {
            f"{f}_similarity": round(edit.similarity, 4), f"{f}_edit_rate": round(edit.edit_rate, 4),
            f"{f}_unchanged": edit.unchanged,
            f"{f}_words_added": edit.words_added, f"{f}_words_removed": edit.words_removed,
        }
    return row
