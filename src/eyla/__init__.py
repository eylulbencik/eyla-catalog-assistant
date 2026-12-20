import csv
import json
import re
import functools
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from eyla import timing
from eyla.apply import Outcome, apply_description, print_seo, print_tags
from eyla.autofill import DEFAULT_LIMIT, run_autofill
from eyla.backup import BackupStore, backup_fields
from eyla.drafts import DraftStore
from eyla.generator import FakeIntroWriter, SuggestionGenerator
from eyla.edits import CSV_COLUMNS, MARKER_KEY, FIELDS, TEXT_FIELDS, FieldSummary, ProductEdit, Summary, analyze_product, csv_row, current_texts, normalize, summarize, summarize_by_field_provider, word_diff
from eyla.compare import compare_models, render_comparison
from eyla.fallback import FallbackGenerator, build_providers
from eyla.gemini_writer import GeminiIntroWriter
from eyla.groq_writer import GroqIntroWriter
from eyla.models import Product
from eyla.retry import WriterError
from eyla.seo_fill import DEFAULT_LIMIT as SEO_LIMIT, fill_all_missing, fill_seo
from eyla.short_description import UnsupportedProduct
from eyla.text import fold, size_range
from eyla.vision import GeminiVisionWriter, VisionService, generate_vision, print_vision
from eyla.vision_fill import fill_vision
from eyla.woo_client import WooClient, WooError

PROJECT_DIR = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_DIR / "config"
EXAMPLES_PATH = CONFIG_DIR / "examples.json"
BACKUP_DB = PROJECT_DIR / "data" / "backups.sqlite"
EDITS_CSV = PROJECT_DIR / "data" / "edits.csv"
DRAFTS_DIR = PROJECT_DIR / "data" / "drafts"
# Tried in this order; `--provider` forces one of them.
PROVIDERS = {
    "gemini": GeminiIntroWriter.from_env,
    "gemini-lite": GeminiIntroWriter.lite_from_env,
    "groq": GroqIntroWriter.from_env,
}

# Category names come from the store, so these keywords are in Turkish.
BRACELET_KEYWORD = "bileklik"
NECKLACE_KEYWORD = "kolye"
SET_KEYWORD = "set"
# Exact category names (folded): these decide which size attribute a product needs.
EARRING_CATEGORIES = {"küpe", "inci küpe"}
RING_CATEGORIES = {"yüzük"}
NO_SIZE_CATEGORIES = {"anahtarlık", "çanta aksesuarı"}  # keychains and bag charms have no size
# Stone values also come from the store; this one marks pearl products.
PEARL_KEYWORD = "İnci"


def _missing_fields(product: Product) -> list[str]:
    """Return the labels of required attributes that are empty for this product."""
    category = " ".join(product.categories).casefold()
    names = {fold(c) for c in product.categories}
    no_size = bool(names & NO_SIZE_CATEGORIES)
    is_set = SET_KEYWORD in category
    has_pearl = any(fold(PEARL_KEYWORD) in fold(stone) for stone in product.stone_types)
    has_other_stone = any(fold(PEARL_KEYWORD) not in fold(stone) for stone in product.stone_types)
    required = [
        ("stone type", product.stone_types, True),
        ("metal", product.metal, True),
        ("pearl size", product.pearl_size, has_pearl),
        ("stone size", product.stone_size, has_other_stone),
        ("clasp type", product.clasp_types, True),
        ("extension chain", product.extension_chain, True),
        ("bracelet size", product.bracelet_sizes, not no_size and (BRACELET_KEYWORD in category or is_set)),
        ("necklace length", product.necklace_lengths, not no_size and (NECKLACE_KEYWORD in category or is_set)),
        ("earring length", product.earring_lengths, not no_size and bool(names & EARRING_CATEGORIES)),
        ("ring size", product.ring_sizes, not no_size and bool(names & RING_CATEGORIES)),
    ]
    return [label for label, values, needed in required if needed and not values]


def _size(product: Product) -> str:
    parts = []
    if product.bracelet_sizes:
        parts.append(f"B: {size_range(product.bracelet_sizes)}")
    if product.necklace_lengths:
        parts.append(f"N: {size_range(product.necklace_lengths)}")
    if product.earring_lengths:
        parts.append(f"E: {size_range(product.earring_lengths)}")
    if product.ring_sizes:
        parts.append(f"R: {', '.join(product.ring_sizes)}")
    return " / ".join(parts) or "-"


def _pop_option(args: list[str], name: str) -> tuple[str | None, list[str]]:
    """Pull `NAME value` / `NAME=value` out of args. Returns (value or None if absent, other args).

    A NAME with no value gives "".
    """
    value: str | None = None
    rest: list[str] = []
    it = iter(args)
    for arg in it:
        if arg == name:
            value = next(it, "")
        elif arg.startswith(f"{name}="):
            value = arg.split("=", 1)[1]
        else:
            rest.append(arg)
    return value, rest


def _split_provider(args: list[str], usage: str, console: Console) -> tuple[str | None, list[str]]:
    """Pull `--provider NAME` out of args. Returns (provider, remaining args)."""
    provider, rest = _pop_option(args, "--provider")
    if provider is not None and provider not in PROVIDERS:
        console.print(f"[red]Usage:[/red] {usage}  (--provider must be one of: {', '.join(PROVIDERS)})")
        raise SystemExit(2)
    return provider, rest


def _timed(command: Callable[[list[str]], None]) -> Callable[[list[str]], None]:
    """Run a command with timing diagnostics: `--verbose` prints a line per external call, and the
    summary table is always printed at the end (also after an error), on stderr."""

    @functools.wraps(command)
    def run(args: list[str]) -> None:
        timing.configure(verbose="--verbose" in args)
        try:
            command([a for a in args if a != "--verbose"])
        finally:
            timing.print_summary()

    return run


def _build_generator(console: Console, provider: str | None) -> FallbackGenerator:
    """One generator per provider, in order; a provider without a key is skipped with a warning."""
    providers = build_providers(
        list(PROVIDERS.items()),
        lambda message: console.print(f"[yellow]Warning:[/yellow] {message}", highlight=False),
        only=provider,
    )
    return FallbackGenerator([
        (
            name,
            SuggestionGenerator(
                CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json",
                writer, EXAMPLES_PATH,
            ),
        )
        for name, writer in providers
    ])


def _build_vision(console: Console) -> VisionService | None:
    """The image model chain (main model, then the lite one), or None with a warning when there is no key."""
    writers = []
    for name, factory in (("gemini", GeminiVisionWriter.from_env), ("gemini-lite", GeminiVisionWriter.lite_from_env)):
        try:
            writers.append((name, factory()))
        except WriterError as e:
            console.print(f"[yellow]Warning:[/yellow] image analysis skipped, {name}: {e}", highlight=False)
    if not writers:
        return None
    checker = SuggestionGenerator(
        CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", FakeIntroWriter(), EXAMPLES_PATH,
    )
    return VisionService(writers, checker, CONFIG_DIR / "colors.json", CONFIG_DIR / "vision.json")


@_timed
def _draft(args: list[str]) -> None:
    """Print an LLM-written draft for one product. Read-only: nothing is written to WooCommerce."""
    console = Console()
    usage = "eyla draft <product_id> [--fresh] [--provider gemini|gemini-lite|groq] [--verbose]"
    provider, ids = _split_provider(args, usage, console)
    fresh = "--fresh" in ids
    ids = [a for a in ids if a != "--fresh"]
    if len(ids) != 1:
        console.print(f"[red]Usage:[/red] {usage}")
        raise SystemExit(2)
    try:
        product_id = int(ids[0])
    except ValueError:
        console.print(f"[red]Error:[/red] product id must be a number, got {ids[0]!r}")
        raise SystemExit(2) from None
    try:
        with WooClient.from_env() as client:
            product = client.get_product(product_id)
        generator = _build_generator(console, provider)
        generator.ensure_supported(product)  # before the image model is asked
        found = generate_vision(_build_vision(console), product, console, fresh=fresh)  # the texts are written from it
        prompt = generator.build_prompt(product, vision=found)
        draft = generator.generate(product, vision=found)
        drafts = DraftStore(DRAFTS_DIR)
        if draft.banned_hits:  # not writable: `apply --write` should generate again
            drafts.delete(product.id)
        else:
            drafts.save(
                product, draft, provider=generator.provider, model=generator.model, created_at=datetime.now(UTC),
                fell_back=generator.fell_back,
            )
    except (WooError, WriterError, UnsupportedProduct) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None

    generator.report(console)
    console.print(Panel(Text("\n".join(generator.example_report(product))), title="Few-shot examples"))
    console.print(Panel(Text(prompt), title="Prompt"))
    not_sent = "Not sent: the meta description is already set, or there is no focus keyphrase."
    console.print(Panel(Text(draft.metadesc_prompt or not_sent), title="Meta description prompt"))
    console.print(Panel(Text(draft.full_text), title=f"Draft: #{product.id} {product.name}"))
    console.print(Panel(Text(draft.short_description), title="Short description"))
    print_seo(console, draft)
    print_tags(console, draft)
    print_vision(console, draft.vision, product)
    hits = ", ".join(f"{phrase} ({group})" for group, phrase in draft.banned_hits)
    console.print(f"[bold]Banned phrases:[/bold] {hits or 'none'}", highlight=False)


def _compare(args: list[str]) -> None:
    """Generate intro + short description with several Groq models and print them side by side.

    Read-only: it fetches the product and calls the models; it never writes or backs up anything.
    """
    console = Console()
    usage = "eyla compare <product_id> --models m1,m2,m3"
    models_arg, ids = _pop_option(args, "--models")
    models = list(dict.fromkeys(m.strip() for m in (models_arg or "").split(",") if m.strip()))
    if len(ids) != 1 or not models:
        console.print(f"[red]Usage:[/red] {usage}")
        raise SystemExit(2)
    try:
        product_id = int(ids[0])
    except ValueError:
        console.print(f"[red]Error:[/red] product id must be a number, got {ids[0]!r}")
        raise SystemExit(2) from None
    try:
        with WooClient.from_env() as client:
            product = client.get_product(product_id)
        generators = {
            model: SuggestionGenerator(
                CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json",
                GroqIntroWriter.from_env(model), EXAMPLES_PATH,
            )
            for model in models
        }
    except (WooError, WriterError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None
    render_comparison(compare_models(product, models, generators.__getitem__), product, console)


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


@_timed
def _apply(args: list[str]) -> None:
    """Preview a generated description; with --write and a typed "y", back up and write it."""
    console = Console()
    usage = "eyla apply <product_id> [--write] [--fresh] [--provider gemini|gemini-lite|groq] [--verbose]"
    provider, args = _split_provider(args, usage, console)
    write, fresh = "--write" in args, "--fresh" in args
    ids = [a for a in args if a not in ("--write", "--fresh")]
    if len(ids) != 1:
        console.print(f"[red]Usage:[/red] {usage}")
        raise SystemExit(2)
    try:
        product_id = int(ids[0])
    except ValueError:
        console.print(f"[red]Error:[/red] product id must be a number, got {ids[0]!r}")
        raise SystemExit(2) from None
    try:
        with WooClient.from_env() as client:
            generator = _build_generator(console, provider)
            BACKUP_DB.parent.mkdir(parents=True, exist_ok=True)
            outcome = apply_description(
                client, generator, BackupStore(BACKUP_DB), product_id,
                write=write, ask=input, console=console, report=generator.report,
                drafts=DraftStore(DRAFTS_DIR), fresh=fresh, wanted_provider=provider,
                vision=_build_vision(console),
            )
    except (WooError, WriterError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None
    if outcome in (Outcome.BANNED, Outcome.UNSUPPORTED, Outcome.BACKUP_FAILED, Outcome.MISMATCH):
        raise SystemExit(1)


def _seo(args: list[str]) -> None:
    """Fill empty Yoast fields only. Dry run by default; --write asks per product."""
    console = Console()
    usage = (
        "eyla seo (<product_id> | --all-missing [--limit N]) [--write] [--fresh] "
        "[--provider gemini|gemini-lite|groq]"
    )
    provider, args = _split_provider(args, usage, console)
    limit_arg, args = _pop_option(args, "--limit")
    flags = ("--write", "--fresh", "--all-missing")
    write, fresh, everything = (flag in args for flag in flags)
    ids = [a for a in args if a not in flags]
    bad_limit = limit_arg is not None and (not everything or not limit_arg.isdigit() or int(limit_arg) < 1)
    if bad_limit or len(ids) != (0 if everything else 1) or not all(a.isdigit() for a in ids):
        console.print(f"[red]Usage:[/red] {usage}", highlight=False)
        raise SystemExit(2)
    try:
        with WooClient.from_env() as client:
            generator = _build_generator(console, provider)
            BACKUP_DB.parent.mkdir(parents=True, exist_ok=True)
            store = BackupStore(BACKUP_DB)
            options = dict(
                write=write, ask=input, console=console, drafts=DraftStore(DRAFTS_DIR / "seo"),
                fresh=fresh, wanted_provider=provider,
            )
            if everything:
                run = fill_all_missing(client, generator, store, limit=int(limit_arg or SEO_LIMIT), **options)
                failed = run.errors > 0
            else:
                outcome = fill_seo(client, generator, store, int(ids[0]), **options)
                failed = outcome in (Outcome.BACKUP_FAILED, Outcome.MISMATCH)
    except (WooError, WriterError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None
    if failed:
        raise SystemExit(1)


@_timed
def _vision(args: list[str]) -> None:
    """Colors (as tags) and empty image alt texts only. Dry run by default; --write asks first."""
    console = Console()
    usage = "eyla vision <product_id> [--write] [--fresh] [--verbose]"
    write, fresh = "--write" in args, "--fresh" in args
    ids = [a for a in args if a not in ("--write", "--fresh")]
    if len(ids) != 1 or not ids[0].isdigit():
        console.print(f"[red]Usage:[/red] {usage}")
        raise SystemExit(2)
    try:
        with WooClient.from_env() as client:
            vision = _build_vision(console)
            if vision is None:
                raise WriterError("No vision model is configured; set GEMINI_API_KEY in .env")
            BACKUP_DB.parent.mkdir(parents=True, exist_ok=True)
            outcome = fill_vision(
                client, vision, BackupStore(BACKUP_DB), int(ids[0]), write=write, fresh=fresh, ask=input, console=console,
            )
    except (WooError, WriterError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None
    if outcome in (Outcome.BACKUP_FAILED, Outcome.MISMATCH):
        raise SystemExit(1)


def _autofill(args: list[str]) -> None:
    """Fill empty draft products with generated texts. Unattended: no prompt, dry run by default."""
    console = Console()
    usage = "eyla autofill [--dry-run | --write] [--limit N] [--id N]"
    limit_arg, rest = _pop_option(args, "--limit")
    id_arg, rest = _pop_option(rest, "--id")
    product_id = None
    if id_arg is not None:
        if not id_arg.isdigit() or int(id_arg) < 1:
            console.print(f"[red]Usage:[/red] {usage}  (--id must be a positive number)")
            raise SystemExit(2)
        product_id = int(id_arg)
    limit = DEFAULT_LIMIT
    if limit_arg is not None:
        if not limit_arg.isdigit() or int(limit_arg) < 1:
            console.print(f"[red]Usage:[/red] {usage}  (--limit must be a positive number)")
            raise SystemExit(2)
        limit = int(limit_arg)
    if any(a not in ("--dry-run", "--write") for a in rest) or ("--dry-run" in rest and "--write" in rest):
        console.print(f"[red]Usage:[/red] {usage}  (--dry-run and --write cannot be combined)")
        raise SystemExit(2)
    write = "--write" in rest
    try:
        with WooClient.from_env() as client:
            generator = _build_generator(console, None)
            BACKUP_DB.parent.mkdir(parents=True, exist_ok=True)
            result = run_autofill(
                client, generator, BackupStore(BACKUP_DB), write=write, limit=limit, console=console, missing_fields=_missing_fields,
                product_id=product_id, vision=_build_vision(console),
            )
    except (WooError, WriterError) as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None
    if result.all_failed:
        raise SystemExit(1)


def _pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _rate(edit_rate: float | None) -> str:
    return "-" if edit_rate is None else _pct(edit_rate)


# Column label per field, in FIELDS order.
EDIT_LABELS = {
    "description": "desc", "short_description": "short", "focus_keyphrase": "keyphrase",
    "seo_title": "title", "meta_description": "meta",
}


def _summary_table(title: str, rows: dict[str, Summary]) -> Table:
    table = Table(title=title)
    for column in ("", "Count", "Unchanged", *(f"Avg {EDIT_LABELS[f]} edit" for f in FIELDS)):
        table.add_column(column)
    for label, s in rows.items():
        table.add_row(
            label, str(s.count), f"{s.unchanged_pct:.1f}%",
            *(_rate(s.avg_edit_rate[f]) for f in FIELDS),
        )
    return table


def _field_provider_table(rows: dict[tuple[str, str], FieldSummary]) -> Table:
    table = Table(title="By field and provider")
    for column in ("Field", "Provider", "Count", "Unchanged", "Avg edit"):
        table.add_column(column)
    for (field, provider), s in rows.items():
        table.add_row(field, provider, str(s.count), f"{s.unchanged_pct:.1f}%", _pct(s.avg_edit_rate))
    return table


def _edits(args: list[str]) -> None:
    """Measure how much humans edited the generated texts. Read-only."""
    console = Console()
    usage = "eyla edits [--show ID | --csv [PATH]]"
    show_arg, rest = _pop_option(args, "--show")
    csv_arg, rest = _pop_option(rest, "--csv")
    if rest or (show_arg is not None and csv_arg is not None) or (
        show_arg is not None and not show_arg.isdigit()
    ):
        console.print(f"[red]Usage:[/red] {usage}  (--show needs a product id and cannot be combined with --csv)")
        raise SystemExit(2)
    try:
        with WooClient.from_env() as client:
            if show_arg is not None:
                products = [client.get_product(int(show_arg))]
            else:
                products = client.list_products()
    except WooError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None

    marked = [p for p in products if p.eyla_generated is not None]
    edits = [e for p in marked if (e := analyze_product(p))]
    if len(edits) < len(marked):
        console.print(f"[yellow]Warning:[/yellow] {len(marked) - len(edits)} product(s) have an unreadable marker, skipped.")
    if show_arg is not None:
        if not edits:
            console.print(f"[red]Error:[/red] product {show_arg} has no readable {MARKER_KEY} marker")
            raise SystemExit(1)
        _show_diff(console, marked[0], edits[0])
        return

    table = Table(title=f"Edited generated texts ({len(edits)})")
    for column in ("ID", "Name", "Status", "Desc provider", "Short provider", *(f"{EDIT_LABELS[f].capitalize()} edit" for f in FIELDS)):
        table.add_column(column)
    for e in edits:
        table.add_row(
            str(e.id), e.name, e.status,
            *(e.fields[f].provider if f in e.fields else "-" for f in TEXT_FIELDS),
            *(_rate(e.fields[f].edit_rate if f in e.fields else None) for f in FIELDS),
        )
    console.print(table)
    if not edits:
        console.print("No products with an _eyla_generated marker.")
        return
    console.print(_summary_table("Summary", {"all": summarize(edits)}))
    console.print(_field_provider_table(summarize_by_field_provider(edits)))

    if csv_arg is not None:
        path = Path(csv_arg) if csv_arg else EDITS_CSV
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=CSV_COLUMNS)
            writer.writeheader()
            writer.writerows(csv_row(e) for e in edits)
        console.print(f"Wrote {len(edits)} row(s) to {path}", highlight=False)


def _show_diff(console: Console, product: Product, edit: ProductEdit) -> None:
    """Colored word diff, generated -> current: removed red, added green."""
    marker = json.loads(product.eyla_generated or "{}")
    current = current_texts(product)
    console.print(f"[bold]#{product.id} {product.name}[/bold]", highlight=False)
    for field in edit.fields:
        text = Text()
        for kind, words in word_diff(normalize(marker.get(field, "")), normalize(current[field])):
            style = {"removed": "red strike", "added": "green"}.get(kind, "")
            text.append(words + " ", style=style)
        console.print(Panel(text, title=f"{field} ({edit.fields[field].provider}): {_pct(edit.fields[field].edit_rate)} edited"))


def main() -> None:
    args = sys.argv[1:]
    if args and args[0] == "edits":
        _edits(args[1:])
        return
    if args and args[0] == "seo":
        _seo(args[1:])
        return
    if args and args[0] == "vision":
        _vision(args[1:])
        return
    if args and args[0] == "autofill":
        _autofill(args[1:])
        return
    if args and args[0] == "apply":
        _apply(args[1:])
        return
    if args and args[0] == "compare":
        _compare(args[1:])
        return
    if args and args[0] == "draft":
        _draft(args[1:])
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
            EXAMPLES_PATH,
        )
        try:
            draft = generator.generate(products[0])
        except UnsupportedProduct as e:
            console.print(f"[yellow]No sample draft for #{products[0].id}: unsupported product: {e}[/yellow]", highlight=False)
        else:
            console.print(Panel(Text(draft.full_text), title=f"Draft: #{products[0].id} {products[0].name}"))
            console.print(Panel(Text(draft.short_description), title="Short description"))
            hits = ", ".join(f"{phrase} ({group})" for group, phrase in draft.banned_hits)
            console.print(f"[bold]Banned phrases:[/bold] {hits or 'none'}", highlight=False)

    warnings = [(p, missing) for p in products if (missing := _missing_fields(p))]
    console.print(f"\n[bold yellow]Warnings ({len(warnings)})[/bold yellow]")
    for p, missing in warnings:
        console.print(f"• #{p.id} {p.name}: missing → {', '.join(missing)}")