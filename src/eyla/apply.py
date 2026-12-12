import difflib
import html
import re
from collections.abc import Callable
from enum import Enum
from typing import Protocol

from rich.console import Console
from rich.table import Table
from rich.text import Text

from eyla.backup import backup_fields
from eyla.generator import SuggestionGenerator
from eyla.models import Product

CONFIRM_PROMPT = "Write to the store? [y/N] "


class Outcome(Enum):
    DRY_RUN = "dry_run"
    BANNED = "banned"
    TOO_LONG = "too_long"
    DECLINED = "declined"
    BACKUP_FAILED = "backup_failed"
    WRITTEN = "written"
    MISMATCH = "mismatch"


class _Client(Protocol):
    def get_product(self, product_id: int) -> Product: ...
    def update_texts(self, product_id: int, description: str, short_description: str) -> None: ...


class _Store(Protocol):
    def save(self, product_id: int, fields: dict[str, str]) -> None: ...


def to_html(text: str) -> str:
    """Plain draft text -> HTML: blank line starts a paragraph, a single newline becomes <br>."""
    paragraphs = (html.escape(block).replace("\n", "<br>") for block in text.split("\n\n"))
    return "\n".join(f"<p>{p}</p>" for p in paragraphs)


def normalize_html(value: str) -> str:
    """Canonical form for comparing what we sent with what WordPress stored.

    WordPress may rewrite the markup on save (<br> -> <br />, newlines between paragraphs,
    entities for emoji), so these differences are not real mismatches.
    """
    value = html.unescape(value)
    value = re.sub(r"<br\s*/?>", "<br>", value)
    value = re.sub(r">\s+<", "><", value)
    return value.strip()


def apply_description(
    client: _Client,
    generator: SuggestionGenerator,
    store: _Store,
    product_id: int,
    *,
    write: bool,
    ask: Callable[[str], str],
    console: Console,
    source_label: Callable[[], str] = lambda: "",
) -> Outcome:
    """Preview a generated description and, only when approved, write it to the store.

    Order is fixed: preview -> banned check -> (dry run stops) -> confirm -> backup -> write -> verify.
    """
    product = client.get_product(product_id)
    draft = generator.generate(product)
    new = {
        "description": to_html(draft.full_text),
        "short_description": to_html(draft.short_description),
    }
    old = {"description": product.description, "short_description": product.short_description}

    for field in new:
        table = Table(title=f"#{product.id} {product.name}: {field}")
        table.add_column("Old", ratio=1)
        table.add_column("New", ratio=1)
        table.add_row(Text(old[field] or "(empty)"), Text(new[field]))
        console.print(table)

    if label := source_label():
        console.print(f"[bold]Written by:[/bold] {label}", highlight=False)
    hits = ", ".join(f"{phrase} ({group})" for group, phrase in draft.banned_hits)
    console.print(f"[bold]Banned phrases:[/bold] {hits or 'none'}", highlight=False)
    if draft.banned_hits:
        console.print("[red]Refusing to write: banned phrases found.[/red]")
        return Outcome.BANNED
    if draft.short_too_long:
        console.print("[red]Refusing to write: short description sentence is too long.[/red]")
        return Outcome.TOO_LONG

    if not write:
        console.print("Dry run: nothing written. Use --write to apply.")
        return Outcome.DRY_RUN

    if ask(CONFIRM_PROMPT).strip().lower() != "y":
        console.print("Cancelled: nothing written.")
        return Outcome.DECLINED

    try:
        store.save(product.id, backup_fields(product))
    except Exception as e:  # any backup failure must stop the write
        console.print(f"[red]Backup failed ({type(e).__name__}): nothing written.[/red]")
        return Outcome.BACKUP_FAILED

    client.update_texts(product.id, new["description"], new["short_description"])

    fetched = client.get_product(product.id)
    stored = {"description": fetched.description, "short_description": fetched.short_description}
    mismatched = [f for f in new if normalize_html(stored[f]) != normalize_html(new[f])]
    if mismatched:
        console.print("[red]Written, but the stored text does not match what was sent. Check the store.[/red]")
        for field in mismatched:
            diff = difflib.unified_diff(
                [repr(line) for line in normalize_html(new[field]).splitlines(keepends=True)],
                [repr(line) for line in normalize_html(stored[field]).splitlines(keepends=True)],
                f"{field} sent (normalized)", f"{field} stored (normalized)", lineterm="",
            )
            console.print(Text("\n".join(diff)))
        return Outcome.MISMATCH
    console.print("[green]Written and verified: stored texts match.[/green]")
    return Outcome.WRITTEN
