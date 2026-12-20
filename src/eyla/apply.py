import difflib
import html
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from enum import Enum
from typing import Protocol

from rich.console import Console
from rich.table import Table
from rich.text import Text

from eyla.backup import backup_fields
from eyla.drafts import DraftStore, SavedDraft
from eyla.edits import MARKER_KEY, parse_marker
from eyla.fallback import FALLBACK_WARNING
from eyla.generator import SHORT_FALLBACK, SHORT_LLM, DescriptionDraft, SuggestionGenerator
from eyla.models import Product
from eyla.seo import CODE_FIELDS, CODE_PROVIDER, YOAST_KEYS
from eyla.short_description import UnsupportedProduct
from eyla.tags import TAGS_FIELD, TAGS_PROVIDER, resolve_tag_ids, same_tags
from eyla.vision import (
    VISION_FIELDS, VisionService, alt_backup_fields, alt_targets, generate_vision, merged_tags, new_color_tags,
    print_vision, vision_marker_values, write_alts,
)

CONFIRM_PROMPT = "Write to the store? [y/N] "
TEMPLATE_PROVIDER = "template"  # drafts saved before the LLM wrote the short description


class Outcome(Enum):
    DRY_RUN = "dry_run"
    BANNED = "banned"
    UNSUPPORTED = "unsupported"
    DECLINED = "declined"
    BACKUP_FAILED = "backup_failed"
    WRITTEN = "written"
    MISMATCH = "mismatch"
    NOTHING = "nothing"  # no field to fill (`eyla seo`)


class _Client(Protocol):
    def get_product(self, product_id: int) -> Product: ...
    def find_tag(self, name: str) -> int | None: ...
    def create_tag(self, name: str) -> int: ...
    def update_content(
        self,
        product_id: int,
        description: str,
        short_description: str,
        meta_data: list[dict[str, str]],
        tag_ids: list[int] | None = None,
    ) -> None: ...
    def update_image_alt(self, media_id: int, alt_text: str) -> None: ...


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


def print_seo(console: Console, draft: DescriptionDraft) -> None:
    """The three Yoast fields of a draft: the new value, "already set", or left out; then warnings."""
    table = Table(title="Yoast SEO")
    table.add_column("Field")
    table.add_column("New", ratio=1)
    for name in YOAST_KEYS:
        if name in draft.seo_already_set:
            value = "skipped: already set"
        else:
            value = draft.seo.get(name, "(left out)")
        table.add_row(name, Text(value))
    console.print(table)
    for warning in draft.seo_warnings:
        console.print(Text(f"Warning: {warning}", style="yellow"))


def print_tags(console: Console, draft: DescriptionDraft) -> None:
    """The "Tags" section of a preview: the names to write, or why there are none."""
    if draft.tags_already_set:
        value = "skipped: already has tags"
    else:
        value = ", ".join(draft.tags) or "(none)"
    console.print(Text(f"Tags: {value}"))


def tags_to_write(draft: DescriptionDraft, current: Product, console: Console) -> list[str]:
    """The draft's tags, unless the product got tags in the store while we were working."""
    if draft.tags and current.tags:
        console.print("tags: skipped: already has tags", highlight=False)
        return []
    return draft.tags


def seo_to_write(draft: DescriptionDraft, current: Product, console: Console) -> dict[str, str]:
    """The draft's Yoast values minus any field that was filled in the store while we were working."""
    taken = [name for name in draft.seo if current.yoast.get(name, "").strip()]
    for name in taken:
        console.print(f"{name}: skipped: already set", highlight=False)
    return {name: value for name, value in draft.seo.items() if name not in taken}


def build_meta_data(
    draft: DescriptionDraft,
    description: str,
    short_description: str,
    seo: dict[str, str],
    *,
    provider: str | None,
    model: str | None,
    now: datetime,
    previous: str | None = None,
    tags: list[str] = [],
    vision_values: dict[str, str] | None = None,
    vision_provider: str | None = None,
    vision_model: str | None = None,
) -> list[dict[str, str]]:
    """The meta_data of the write: the Yoast keys, then the `_eyla_generated` marker.

    `previous` is the product's old marker: Yoast entries of fields not written this time are kept,
    so `eyla edits` can still measure them.
    """
    llm = {"provider": provider, "model": model}
    values = {"description": description, "short_description": short_description}
    short = {
        SHORT_LLM: llm,  # same provider as the intro
        SHORT_FALLBACK: {"provider": SHORT_FALLBACK, "model": draft.short_template_id},
    }.get(draft.short_source, {"provider": TEMPLATE_PROVIDER, "model": draft.short_template_id})
    fields = {"description": llm, "short_description": short}
    old = (parse_marker(previous) if previous else None) or {}
    for name in YOAST_KEYS:
        if name in seo:
            values[name] = seo[name]
            fields[name] = {"provider": CODE_PROVIDER, "model": ""} if name in CODE_FIELDS else llm
        elif name in old and name in old.get("fields", {}):
            values[name], fields[name] = old[name], old["fields"][name]
    if tags:
        values[TAGS_FIELD] = ", ".join(tags)
        fields[TAGS_FIELD] = {"provider": TAGS_PROVIDER, "model": ""}
    elif TAGS_FIELD in old and TAGS_FIELD in old.get("fields", {}):
        values[TAGS_FIELD], fields[TAGS_FIELD] = old[TAGS_FIELD], old["fields"][TAGS_FIELD]
    for name, value in (vision_values or {}).items():  # colors, alt_text: written by the image model
        values[name], fields[name] = value, {"provider": vision_provider, "model": vision_model}
    for name in VISION_FIELDS:  # kept as they were when this write did not touch them
        if name not in values and name in old and name in old.get("fields", {}):
            values[name], fields[name] = old[name], old["fields"][name]
    marker = {**values, "fields": fields, "generated_at": now.astimezone(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    return [
        *({"key": YOAST_KEYS[name], "value": value} for name, value in seo.items()),
        {"key": MARKER_KEY, "value": json.dumps(marker, ensure_ascii=False)},
    ]


def mismatched_fields(sent: dict[str, str], fetched: Product) -> dict[str, str]:
    """{field: stored value} for every sent field the store does not hold as sent."""
    stored = {
        "description": fetched.description, "short_description": fetched.short_description, **fetched.yoast,
        TAGS_FIELD: ", ".join(fetched.tags),
    }

    def differs(name: str, value: str) -> bool:
        if name == TAGS_FIELD:  # sent as "a, b": the store may return them in another order
            return not same_tags(value.split(", "), fetched.tags)
        return normalize_html(stored.get(name, "")) != normalize_html(value)

    return {name: stored.get(name, "") for name, value in sent.items() if differs(name, value)}


def saved_draft(
    drafts: DraftStore, product: Product, fresh: bool, wanted_provider: str | None, console: Console
) -> SavedDraft | None:
    """The saved draft to write, or None after saying why a new one is generated."""
    if fresh:
        reason = "--fresh was given"
    else:
        found = drafts.load(product)
        if isinstance(found, str):
            reason = found
        elif wanted_provider and found.provider != wanted_provider:
            reason = f"The saved draft is from {found.provider}, not from {wanted_provider}"
        else:
            console.print(f"Using saved draft from {found.created_at:%Y-%m-%d %H:%M} UTC", highlight=False)
            if found.provider:
                console.print(f"Written by: {found.provider}", highlight=False)
            if found.fell_back:
                console.print(f"[yellow]{FALLBACK_WARNING}[/yellow]")
            return found
    console.print(f"{reason}; generating a new draft.", highlight=False)
    return None


def apply_description(
    client: _Client,
    generator: SuggestionGenerator,
    store: _Store,
    product_id: int,
    *,
    write: bool,
    ask: Callable[[str], str],
    console: Console,
    report: Callable[[Console], None] = lambda console: None,
    now: Callable[[], datetime] = lambda: datetime.now(UTC),
    drafts: DraftStore | None = None,
    fresh: bool = False,
    wanted_provider: str | None = None,
    vision: VisionService | None = None,
) -> Outcome:
    """Preview a generated description and, only when approved, write it to the store.

    Order is fixed: preview -> banned check -> (dry run stops) -> confirm -> backup -> write -> verify.

    Every new draft that is previewed is saved in `drafts`; a write reuses it while the product is
    unchanged, unless `fresh` or `wanted_provider` asks for another one.
    """
    product = client.get_product(product_id)
    saved = saved_draft(drafts, product, fresh, wanted_provider, console) if drafts and write else None
    if saved:
        draft, provider, model = saved.draft, saved.provider, saved.model
    else:
        try:
            if vision:
                generator.ensure_supported(product)  # before the image model is asked
            found = generate_vision(vision, product, console, fresh=fresh)  # the facts the texts are written from
            draft = generator.generate(product, vision=found)
        except UnsupportedProduct as e:
            if drafts:
                drafts.delete(product.id)
            console.print(f"[red]Refusing to write: unsupported product: {e}[/red]", highlight=False)
            return Outcome.UNSUPPORTED
        provider, model = getattr(generator, "provider", None), getattr(generator, "model", None)
        if drafts:
            if draft.banned_hits:  # it could never be written; the next run should generate again
                drafts.delete(product.id)
            else:
                drafts.save(
                    product, draft, provider=provider, model=model, created_at=now(),
                    fell_back=getattr(generator, "fell_back", False),
                )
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

    print_seo(console, draft)
    print_tags(console, draft)
    if draft.vision or vision:
        print_vision(console, draft.vision, product)
    if not saved:
        report(console)
    hits = ", ".join(f"{phrase} ({group})" for group, phrase in draft.banned_hits)
    console.print(f"[bold]Banned phrases:[/bold] {hits or 'none'}", highlight=False)
    if draft.banned_hits:
        console.print("[red]Refusing to write: banned phrases found.[/red]")
        return Outcome.BANNED

    if not write:
        console.print("Dry run: nothing written. Use --write to apply.")
        return Outcome.DRY_RUN

    if ask(CONFIRM_PROMPT).strip().lower() != "y":
        console.print("Cancelled: nothing written.")
        return Outcome.DECLINED

    current = client.get_product(product.id)  # generating and confirming take a while
    colors = draft.vision.colors if draft.vision else []
    targets = alt_targets(draft.vision, current)  # only images whose alt is still empty
    try:
        store.save(current.id, {**backup_fields(current), **alt_backup_fields(current, targets)})
    except Exception as e:  # any backup failure must stop the write
        console.print(f"[red]Backup failed ({type(e).__name__}): nothing written.[/red]")
        return Outcome.BACKUP_FAILED

    seo = seo_to_write(draft, current, console)
    tags = tags_to_write(draft, current, console)
    all_tags = merged_tags(tags, current, colors)  # code tags plus the colors
    tag_ids = resolve_tag_ids(client, all_tags) if all_tags else None  # the only place tags are created
    written_alts = write_alts(client, targets, console)
    written_colors = new_color_tags(tags, current, colors)
    meta_data = build_meta_data(
        draft, new["description"], new["short_description"], seo,
        provider=provider, model=model,
        now=now(), previous=current.eyla_generated, tags=tags,
        vision_values=vision_marker_values(
            written_colors, written_alts, draft.vision.visual_summary if draft.vision else ""
        ),
        vision_provider=draft.vision.provider if draft.vision else None,
        vision_model=draft.vision.model if draft.vision else None,
    )
    client.update_content(product.id, new["description"], new["short_description"], meta_data, tag_ids)

    sent = {**new, **seo, **({TAGS_FIELD: ", ".join(all_tags)} if all_tags else {})}
    mismatched = mismatched_fields(sent, client.get_product(product.id))
    if mismatched:
        console.print("[red]Written, but the stored text does not match what was sent. Check the store.[/red]")
        for field, stored in mismatched.items():
            diff = difflib.unified_diff(
                [repr(line) for line in normalize_html(sent[field]).splitlines(keepends=True)],
                [repr(line) for line in normalize_html(stored).splitlines(keepends=True)],
                f"{field} sent (normalized)", f"{field} stored (normalized)", lineterm="",
            )
            console.print(Text("\n".join(diff)))
        return Outcome.MISMATCH
    if drafts:
        drafts.delete(product.id)
    console.print("[green]Written and verified: stored texts match.[/green]")
    return Outcome.WRITTEN
