from rich.console import Console
from rich.table import Table

from eyla.models import Product
from eyla.woo_client import WooClient, WooError


def _missing_fields(product: Product) -> list[str]:
    return [label for label, values in (("taş türü", product.tas_turu), ("ölçü", product.olcu)) if not values]


def main() -> None:
    console = Console()
    try:
        with WooClient.from_env() as client:
            products = client.list_products()
    except WooError as e:
        console.print(f"[red]Hata:[/red] {e}")
        raise SystemExit(1) from None

    table = Table(title=f"Ürünler ({len(products)})")
    for column in ("ID", "Ad", "Durum", "Fiyat", "Kategori", "Taş türü", "Ölçü", "Foto"):
        table.add_column(column)
    for p in products:
        table.add_row(
            str(p.id), p.name, p.status, p.price or "-",
            ", ".join(p.categories), ", ".join(p.tas_turu), ", ".join(p.olcu),
            str(len(p.image_urls)),
        )
    console.print(table)

    warnings = [(p, missing) for p in products if (missing := _missing_fields(p))]
    console.print(f"\n[bold yellow]Uyarılar ({len(warnings)})[/bold yellow]")
    for p, missing in warnings:
        console.print(f"• #{p.id} {p.name}: eksik → {', '.join(missing)}")
