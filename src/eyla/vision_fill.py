"""`eyla vision`: colors (as tags) and image alt texts only, for products that already have texts."""

from collections.abc import Callable
from datetime import UTC, datetime
from typing import Protocol

from rich.console import Console
from rich.markup import escape
from rich.text import Text

from eyla.apply import CONFIRM_PROMPT, Outcome
from eyla.backup import backup_fields
from eyla.edits import MARKER_KEY
from eyla.models import Product
from eyla.seo_fill import build_marker
from eyla.tags import same_tags, resolve_tag_ids
from eyla.vision import (
    VisionService, alt_backup_fields, alt_targets, merged_tags, new_color_tags, print_vision,
    vision_marker_values, write_alts,
)


class _Client(Protocol):
    def get_product(self, product_id: int) -> Product: ...
    def find_tag(self, name: str) -> int | None: ...
    def create_tag(self, name: str) -> int: ...
    def update_meta(self, product_id: int, meta_data: list[dict[str, str]], tag_ids: list[int] | None = None) -> None: ...
    def update_image_alt(self, media_id: int, alt_text: str) -> None: ...


class _Store(Protocol):
    def save(self, product_id: int, fields: dict[str, str]) -> None: ...


def fill_vision(
    client: _Client,
    vision: VisionService,
    store: _Store,
    product_id: int,
    *,
    write: bool,
    fresh: bool = False,
    ask: Callable[[str], str],
    console: Console,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Outcome:
    """Preview colors and alt texts and, only when approved, write them.

    Order: preview -> (dry run stops) -> confirm -> backup -> alt texts -> tags and marker -> verify.
    Only images whose alt is empty get a text; existing tags are kept and the colors added to them.
    """
    product = client.get_product(product_id)
    label = escape(f"#{product.id} {product.name} ({product.status})")
    console.print(f"[bold]{label}[/bold]", highlight=False)
    draft = vision.analyze(product, fresh=fresh)
    print_vision(console, draft, product)
    if draft is None or not (draft.colors or draft.alt_texts or draft.visual_summary):
        console.print("Nothing to write for this product.")
        return Outcome.NOTHING
    if not write:
        console.print("Dry run: nothing written. Use --write to apply.")
        return Outcome.DRY_RUN
    if ask(CONFIRM_PROMPT).strip().lower() != "y":
        console.print("Cancelled: nothing written.")
        return Outcome.DECLINED

    current = client.get_product(product.id)  # analyzing and confirming take a while
    targets = alt_targets(draft, current)
    colors = new_color_tags([], current, draft.colors)
    if not targets and not colors and not draft.visual_summary:
        console.print("Nothing left to write.")
        return Outcome.NOTHING
    try:
        store.save(current.id, {**backup_fields(current), **alt_backup_fields(current, targets)})
    except Exception as e:  # any backup failure must stop the write
        console.print(f"[red]Backup failed ({type(e).__name__}): nothing written.[/red]")
        return Outcome.BACKUP_FAILED

    written = write_alts(client, targets, console)
    tags = merged_tags([], current, colors)
    tag_ids = resolve_tag_ids(client, tags) if tags else None  # the only place tags are created
    values = vision_marker_values(colors, written, draft.visual_summary)
    meta_data: list[dict[str, str]] = []
    marker = build_marker(values, current.eyla_generated, provider=draft.provider, model=draft.model, now=now())
    if marker is None:
        console.print(f"[yellow]Warning:[/yellow] the {MARKER_KEY} marker cannot be read; it is left as it is.")
    elif values:
        meta_data.append({"key": MARKER_KEY, "value": marker})
    if tags or meta_data:
        client.update_meta(product.id, meta_data, tag_ids)

    fetched = client.get_product(product.id)
    stored_alts = {image.id: image.alt for image in fetched.images}
    wrong = [f"alt of image {i}" for i, alt in written.items() if stored_alts.get(i, "") != alt]
    if tags and not same_tags(tags, fetched.tags):
        wrong.append("tags")
    if wrong:
        console.print(Text(f"Written, but the store does not match: {', '.join(wrong)}. Check the product.", style="red"))
        return Outcome.MISMATCH
    console.print("[green]Written and verified.[/green]")
    return Outcome.WRITTEN
