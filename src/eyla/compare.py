import time
from collections.abc import Callable
from dataclasses import dataclass, field

from rich.console import Console
from rich.table import Table
from rich.text import Text

from eyla.generator import SuggestionGenerator
from eyla.models import Product
from eyla.retry import NETWORK_ERRORS, WriterError
from eyla.short_description import UnsupportedProduct


@dataclass
class ModelResult:
    model: str
    intro: str = ""
    short: str = ""
    banned: list[str] = field(default_factory=list)
    seconds: float = 0.0
    error: str | None = None


def compare_models(
    product: Product,
    models: list[str],
    generator_for: Callable[[str], SuggestionGenerator],
    clock: Callable[[], float] = time.perf_counter,
) -> list[ModelResult]:
    """Generate the intro and short description with each model. Read-only: nothing is saved or written.

    A model that fails is recorded with its error; the others still run.
    """
    results = []
    for model in models:
        start = clock()
        try:
            draft = generator_for(model).generate(product, with_seo=False)
        except (WriterError, UnsupportedProduct) as e:
            results.append(ModelResult(model, seconds=clock() - start, error=str(e)))
        except NETWORK_ERRORS:
            results.append(ModelResult(model, seconds=clock() - start, error="network error"))
        else:
            results.append(
                ModelResult(
                    model,
                    intro=draft.intro,
                    short=draft.short_description,
                    banned=[f"{phrase} ({group})" for group, phrase in draft.banned_hits],
                    seconds=clock() - start,
                )
            )
    return results


def render_comparison(results: list[ModelResult], product: Product, console: Console) -> None:
    """One column per model, one row per thing to compare."""
    table = Table(title=f"#{product.id} {product.name}: model comparison (read-only)", show_lines=True)
    table.add_column("")
    for r in results:
        table.add_column(r.model, ratio=1)
    table.add_row("Intro", *(Text(f"FAILED: {r.error}", style="red") if r.error else Text(r.intro) for r in results))
    table.add_row("Short description", *(Text(r.short) for r in results))
    table.add_row("Time", *(Text(f"{r.seconds:.1f}s") for r in results))
    table.add_row("Banned hits", *(Text(", ".join(r.banned) or "none") for r in results))
    console.print(table)
