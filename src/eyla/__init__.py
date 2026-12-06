import re

from rich.console import Console
from rich.table import Table

from eyla.models import Product
from eyla.woo_client import WooClient, WooError

# Category names come from the store, so these keywords are in Turkish.
BRACELET_KEYWORD = "bileklik"
NECKLACE_KEYWORD = "kolye"
SET_KEYWORD = "set"


def _missing_fields(product: Product) -> list[str]:
    """Return the labels of required attributes that are empty for this product."""
    category = " ".join(product.categories).casefold()
    is_set = SET_KEYWORD in category
    required = [
        ("stone type", product.stone_types, True),
        ("clasp type", product.clasp_types, True),
        ("extension chain", product.extension_chain, True),
        ("bracelet size", product.bracelet_sizes, BRACELET_KEYWORD in category or is_set),
        ("necklace length", product.necklace_lengths, NECKLACE_KEYWORD in category or is_set),
    ]
    return [label for label, values, needed in required if needed and not values]


def _range(options: list[str]) -> str:
    """["17 cm", "18 cm", "20 cm"] -> "17–20 cm". Falls back to joining the options."""
    numbers = [n.replace(",", ".") for o in options for n in re.findall(r"\d+(?:[.,]\d+)?", o)]
    if not numbers:
        return ", ".join(options)
    values = sorted(float(n) for n in numbers)
    lo, hi = f"{values[0]:g}", f"{values[-1]:g}"
    return f"{lo} cm" if lo == hi else f"{lo}–{hi} cm"


def _size(product: Product) -> str:
    parts = []
    if product.bracelet_sizes:
        parts.append(f"B: {_range(product.bracelet_sizes)}")
    if product.necklace_lengths:
        parts.append(f"N: {_range(product.necklace_lengths)}")
    return " / ".join(parts) or "-"


def main() -> None:
    console = Console()
    try:
        with WooClient.from_env() as client:
            products = client.list_products()
    except WooError as e:
        console.print(f"[red]Error:[/red] {e}")
        raise SystemExit(1) from None

    table = Table(title=f"Products ({len(products)})")
    for column in ("ID", "Name", "Status", "Price", "Category", "Stone", "Size", "Clasp", "Extension", "Photos"):
        table.add_column(column)
    for p in products:
        table.add_row(
            str(p.id), p.name, p.status, p.price or "-",
            ", ".join(p.categories), ", ".join(p.stone_types) or "-", _size(p),
            ", ".join(p.clasp_types) or "-", ", ".join(p.extension_chain) or "-",
            str(len(p.image_urls)),
        )
    console.print(table)

    warnings = [(p, missing) for p in products if (missing := _missing_fields(p))]
    console.print(f"\n[bold yellow]Warnings ({len(warnings)})[/bold yellow]")
    for p, missing in warnings:
        console.print(f"• #{p.id} {p.name}: missing → {', '.join(missing)}")