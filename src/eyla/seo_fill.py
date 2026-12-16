"""`eyla seo`: fill the empty Yoast fields of a product. The texts are never read for writing."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Protocol

from rich.console import Console
from rich.markup import escape
from rich.table import Table
from rich.text import Text

from eyla.apply import CONFIRM_PROMPT, Outcome, mismatched_fields, print_seo, saved_draft, seo_to_write
from eyla.backup import backup_fields
from eyla.drafts import DraftStore
from eyla.edits import MARKER_KEY, field_sources, parse_marker
from eyla.generator import DescriptionDraft
from eyla.models import Product
from eyla.retry import WriterError
from eyla.seo import CODE_FIELDS, CODE_PROVIDER, YOAST_KEYS
from eyla.short_description import UnsupportedProduct
from eyla.woo_client import WooError

DEFAULT_LIMIT = 5
STATUSES = ("publish", "draft")


class _Client(Protocol):
    def list_products(self) -> list[Product]: ...
    def get_product(self, product_id: int) -> Product: ...
    def update_meta(self, product_id: int, meta_data: list[dict[str, str]]) -> None: ...


class _Store(Protocol):
    def save(self, product_id: int, fields: dict[str, str]) -> None: ...


class _Generator(Protocol):
    provider: str | None
    model: str | None
    fell_back: bool

    def generate_seo(self, product: Product) -> DescriptionDraft: ...
    def report(self, console: Console) -> None: ...


def missing_seo(product: Product) -> list[str]:
    return [name for name in YOAST_KEYS if not product.yoast.get(name, "").strip()]


def build_marker(
    seo: dict[str, str], previous: str | None, *, provider: str | None, model: str | None, now: datetime
) -> str | None:
    """The `_eyla_generated` value with the written SEO fields merged into the old one.

    Every other entry is kept as it was. None when the old value cannot be read: it is then
    left alone rather than replaced.
    """
    marker: dict = {}
    if previous:
        try:
            marker = json.loads(previous)
        except ValueError:
            return None
        if not isinstance(marker, dict):
            return None
    fields = marker.get("fields")
    if not isinstance(fields, dict):
        # An old marker has one provider for everything: spell it out before adding per-field entries.
        sources = field_sources(parse_marker(previous)) if marker else {}
        fields = {name: {"provider": p, "model": m} for name, (p, m) in sources.items()}
    for name, value in seo.items():
        marker[name] = value
        fields[name] = (
            {"provider": CODE_PROVIDER, "model": ""} if name in CODE_FIELDS
            else {"provider": provider, "model": model}
        )
    marker["fields"] = fields
    marker.setdefault("generated_at", now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"))
    return json.dumps(marker, ensure_ascii=False)


def fill_seo(
    client: _Client,
    generator: _Generator,
    store: _Store,
    product_id: int,
    *,
    write: bool,
    ask: Callable[[str], str],
    console: Console,
    drafts: DraftStore,
    fresh: bool = False,
    wanted_provider: str | None = None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
) -> Outcome:
    """Preview the missing Yoast fields and, only when approved, write them.

    Order: preview -> (dry run stops) -> confirm -> backup -> write the meta keys -> verify.
    """
    product = client.get_product(product_id)
    label = escape(f"#{product.id} {product.name} ({product.status})")
    if product.status not in STATUSES:
        console.print(f"{label}: only published and draft products are filled.", highlight=False)
        return Outcome.NOTHING
    if not missing_seo(product):
        drafts.delete(product.id)
        console.print(f"{label}: nothing to fill, every Yoast field is set.", highlight=False)
        return Outcome.NOTHING

    console.print(f"[bold]{label}[/bold]", highlight=False)
    saved = saved_draft(drafts, product, fresh, wanted_provider, console) if write else None
    if saved:
        draft, provider, model = saved.draft, saved.provider, saved.model
    else:
        draft = generator.generate_seo(product)
        provider, model = generator.provider, generator.model
        if draft.seo:
            drafts.save(
                product, draft, provider=provider, model=model, created_at=now(), fell_back=generator.fell_back
            )
        else:
            drafts.delete(product.id)
    print_seo(console, draft)
    if not saved and "meta_description" in draft.seo:  # the only field a model writes
        generator.report(console)

    if not draft.seo:
        console.print("Nothing to write for this product.")
        return Outcome.NOTHING
    if not write:
        console.print("Dry run: nothing written. Use --write to apply.")
        return Outcome.DRY_RUN
    if ask(CONFIRM_PROMPT).strip().lower() != "y":
        console.print("Cancelled: nothing written.")
        return Outcome.DECLINED

    current = client.get_product(product.id)  # generating and confirming take a while
    seo = seo_to_write(draft, current, console)
    if not seo:
        console.print("Nothing left to write.")
        return Outcome.NOTHING
    try:
        store.save(current.id, backup_fields(current))
    except Exception as e:  # any backup failure must stop the write
        console.print(f"[red]Backup failed ({type(e).__name__}): nothing written.[/red]")
        return Outcome.BACKUP_FAILED

    meta_data = [{"key": YOAST_KEYS[name], "value": value} for name, value in seo.items()]
    marker = build_marker(seo, current.eyla_generated, provider=provider, model=model, now=now())
    if marker is None:
        console.print(f"[yellow]Warning:[/yellow] the {MARKER_KEY} marker cannot be read; it is left as it is.")
    else:
        meta_data.append({"key": MARKER_KEY, "value": marker})
    client.update_meta(product.id, meta_data)

    mismatched = mismatched_fields(seo, client.get_product(product.id))
    if mismatched:
        console.print("[red]Written, but the store does not match what was sent. Check the product.[/red]")
        for name, stored in mismatched.items():
            console.print(Text(f"{name}: sent {seo[name]!r}, stored {stored!r}"))
        return Outcome.MISMATCH
    drafts.delete(product.id)
    console.print("[green]Written and verified.[/green]")
    return Outcome.WRITTEN


@dataclass
class SeoRun:
    processed: int = 0  # products with something to write (shown, written or declined)
    written: int = 0
    errors: int = 0


def fill_all_missing(
    client: _Client,
    generator: _Generator,
    store: _Store,
    *,
    limit: int,
    console: Console,
    **options,
) -> SeoRun:
    """List every published or draft product with an empty Yoast field, then run fill_seo on them in
    id order until `limit` had something to write. A failure is reported and the run goes on.
    """
    candidates = sorted(
        (p for p in client.list_products() if p.status in STATUSES and missing_seo(p)), key=lambda p: p.id
    )
    table = Table(title=f"Products with empty Yoast fields ({len(candidates)})")
    for column in ("ID", "Name", "Status", "Empty"):
        table.add_column(column)
    for p in candidates:
        table.add_row(str(p.id), Text(p.name), p.status, ", ".join(missing_seo(p)))
    console.print(table)

    run = SeoRun()
    for p in candidates:
        if run.processed >= limit:
            break
        try:
            outcome = fill_seo(client, generator, store, p.id, console=console, **options)
        except (WriterError, WooError, UnsupportedProduct) as e:
            run.errors += 1
            console.print(f"[red]Error[/red] #{p.id}: {escape(str(e))}", highlight=False)
            continue
        if outcome is not Outcome.NOTHING:
            run.processed += 1
        run.written += outcome in (Outcome.WRITTEN, Outcome.MISMATCH)
        run.errors += outcome in (Outcome.BACKUP_FAILED, Outcome.MISMATCH)
    console.print(
        f"[bold]Processed {run.processed} (limit {limit}) / written {run.written} / errors {run.errors}[/bold]",
        highlight=False,
    )
    return run
