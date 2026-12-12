import re
import sys
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from eyla.apply import Outcome, apply_description
from eyla.backup import BackupStore, backup_fields
from eyla.generator import FakeIntroWriter, SuggestionGenerator
from eyla.fallback import FallbackWriter, build_fallback_writer
from eyla.gemini_writer import GeminiIntroWriter
from eyla.groq_writer import GroqIntroWriter
from eyla.models import Product
from eyla.retry import WriterError
from eyla.text import fold, size_range
from eyla.woo_client import WooClient, WooError

PROJECT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_DIR / "config"
BACKUP_DB = PROJECT_DIR / "data" / "backups.sqlite"

# Category names come from the store, so these keywords are in Turkish.
BRACELET_KEYWORD = "bileklik"
NECKLACE_KEYWORD = "kolye"
SET_KEYWORD = "set"
# Stone values also come from the store; this one marks pearl products.
PEARL_KEYWORD = "İnci"


def _missing_fields(product: Product) -> list[str]:
    """Return the labels of required attributes that are empty for this product."""
    category = " ".join(product.categories).casefold()
    is_set = SET_KEYWORD in category
    has_pearl = any(fold(PEARL_KEYWORD) in fold(stone) for stone in product.stone_types)
    required = [
        ("stone type", product.stone_types, True),
        ("metal", product.metal, True),
        ("pearl size", product.pearl_size, has_pearl),
        ("clasp type", product.clasp_types, True),
        ("extension chain", product.extension_chain, True),
        ("bracelet size", product.bracelet_sizes, BRACELET_KEYWORD in category or is_set),
        ("necklace length", product.necklace_lengths, NECKLACE_KEYWORD in category or is_set),
    ]
    return [label for label, values, needed in required if needed and not values]


def _size(product: Product) -> str:
    parts = []
    if product.bracelet_sizes:
        parts.append(f"B: {size_range(product.bracelet_sizes)}")
    if product.necklace_lengths:
        parts.append(f"N: {size_range(product.necklace_lengths)}")
    return " / ".join(parts) or "-"


def _build_writer(console: Console) -> FallbackWriter:
    """Gemini first, Groq as fallback; a provider without a key is skipped with a warning."""
    return build_fallback_writer(
        [("gemini", GeminiIntroWriter.from_env), ("groq", GroqIntroWriter.from_env)],
        lambda message: console.print(f"[yellow]Warning:[/yellow] {message}", highlight=False),
    )


def _draft(product_id_arg: str) -> None:
    """Print an LLM-written draft for one product. Read-only: nothing is written to WooCommerce."""
    console = Console()
    try:
        product_id = int(product_id_arg)
    except ValueError:
        console.print(f"[red]Error:[/red] product id must be a number, got {product_id_arg!r}")
        raise SystemExit(2) from None
    try:
        with WooClient.from_env() as client:
            product = client.get_product(product_id)
        writer = _build_writer(console)
        generator = SuggestionGenerator(
            CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", writer
        )
        prompt = generator.build_prompt(product)
        draft = generator.generate(product)
    except (WooError, WriterError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None

    console.print(f"[bold]Written by:[/bold] {writer.summary}", highlight=False)
    console.print(Panel(Text(prompt), title="Prompt"))
    console.print(Panel(Text(draft.full_text), title=f"Draft: #{product.id} {product.name}"))
    console.print(Panel(Text(draft.short_description), title="Short description"))
    if draft.short_too_long:
        console.print("[red]Short description sentence is too long.[/red]")
    hits = ", ".join(f"{phrase} ({group})" for group, phrase in draft.banned_hits)
    console.print(f"[bold]Banned phrases:[/bold] {hits or 'none'}", highlight=False)


def _backup(product_id_arg: str) -> None:
    """Save a product's text fields to the local backup database. Read-only towards WooCommerce."""
    console = Console()
    try:
        product_id = int(product_id_arg)
    except ValueError:
        console.print(f"[red]Error:[/red] product id must be a number, got {product_id_arg!r}")
        raise SystemExit(2) from None
    try:
        with WooClient.from_env() as client:
            product = client.get_product(product_id)
    except WooError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None

    BACKUP_DB.parent.mkdir(parents=True, exist_ok=True)
    fields = backup_fields(product)
    BackupStore(BACKUP_DB).save(product.id, fields)
    console.print(f"Saved {len(fields)} fields for #{product.id} {product.name} to {BACKUP_DB}", highlight=False)


def _apply(args: list[str]) -> None:
    """Preview a generated description; with --write and a typed "y", back up and write it."""
    console = Console()
    write = "--write" in args
    ids = [a for a in args if a != "--write"]
    if len(ids) != 1:
        console.print("[red]Usage:[/red] eyla apply <product_id> [--write]")
        raise SystemExit(2)
    try:
        product_id = int(ids[0])
    except ValueError:
        console.print(f"[red]Error:[/red] product id must be a number, got {ids[0]!r}")
        raise SystemExit(2) from None
    try:
        with WooClient.from_env() as client:
            writer = _build_writer(console)
            generator = SuggestionGenerator(
                CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", writer
            )
            BACKUP_DB.parent.mkdir(parents=True, exist_ok=True)
            outcome = apply_description(
                client, generator, BackupStore(BACKUP_DB), product_id,
                write=write, ask=input, console=console, source_label=lambda: writer.summary,
            )
    except (WooError, WriterError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None
    if outcome in (Outcome.BANNED, Outcome.TOO_LONG, Outcome.BACKUP_FAILED, Outcome.MISMATCH):
        raise SystemExit(1)


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "apply":
        _apply(args[1:])
        return
    if args and args[0] == "draft":
        if len(args) != 2:
            Console().print("[red]Usage:[/red] eyla draft <product_id>")
            raise SystemExit(2)
        _draft(args[1])
        return
    if args and args[0] == "backup":
        if len(args) != 2:
            Console().print("[red]Usage:[/red] eyla backup <product_id>")
            raise SystemExit(2)
        _backup(args[1])
        return
    console = Console()
    try:
        with WooClient.from_env() as client:
            products = client.list_products()
    except WooError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None

    table = Table(title=f"Products ({len(products)})")
    for column in ("ID", "Name", "Status", "Price", "Category", "Stone", "Metal", "Size", "Pearl size", "Clasp", "Extension", "Photos"):
        table.add_column(column)
    for p in products:
        table.add_row(
            str(p.id), p.name, p.status, p.price or "-",
            ", ".join(p.categories), ", ".join(p.stone_types) or "-",
            ", ".join(p.metal) or "-", _size(p), ", ".join(p.pearl_size) or "-",
            ", ".join(p.clasp_types) or "-", ", ".join(p.extension_chain) or "-",
            str(len(p.image_urls)),
        )
    console.print(table)

    if products:
        generator = SuggestionGenerator(
            CONFIG_DIR / "description_template.json",
            CONFIG_DIR / "banned_phrases.json",
            FakeIntroWriter(),
        )
        draft = generator.generate(products[0])
        console.print(Panel(Text(draft.full_text), title=f"Draft: #{products[0].id} {products[0].name}"))
        console.print(Panel(Text(draft.short_description), title="Short description"))
        hits = ", ".join(f"{phrase} ({group})" for group, phrase in draft.banned_hits)
        console.print(f"[bold]Banned phrases:[/bold] {hits or 'none'}", highlight=False)

    warnings = [(p, missing) for p in products if (missing := _missing_fields(p))]
    console.print(f"\n[bold yellow]Warnings ({len(warnings)})[/bold yellow]")
    for p, missing in warnings:
        console.print(f"• #{p.id} {p.name}: missing → {', '.join(missing)}")