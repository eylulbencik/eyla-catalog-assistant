from collections.abc import Callable

from rich.console import Console

from eyla.generator import DescriptionDraft, IntroWriter, SuggestionGenerator
from eyla.models import Product
from eyla.retry import NETWORK_ERRORS, WriterError
from eyla.vision import VisionDraft


FALLBACK_WARNING = "Fallback provider wrote this draft, read carefully."


class AllWritersFailed(WriterError):
    """Every configured provider failed (each one after its own retries)."""


class FallbackGenerator:
    """Generates a whole draft with one provider; if any part fails, redoes it with the next.

    A draft is never mixed: the intro and the short description always come from the same
    provider. Providers are tried in order, and only a WriterError (raised by a provider after its
    own retries) or a raw network error moves on to the next one.
    """

    def __init__(self, generators: list[tuple[str, SuggestionGenerator]]) -> None:
        self._generators = generators
        self.provider: str | None = None
        self.model: str | None = None
        self.fell_back = False

    def build_prompt(self, product: Product, vision: VisionDraft | None = None) -> str:
        return self._generators[0][1].build_prompt(product, vision=vision)

    def example_report(self, product: Product) -> list[str]:
        return self._generators[0][1].example_report(product)

    def ensure_supported(self, product: Product) -> None:
        self._generators[0][1].ensure_supported(product)

    def generate(self, product: Product, vision: VisionDraft | None = None) -> DescriptionDraft:
        return self._first_working(lambda generator: generator.generate(product, vision=vision))

    def generate_seo(self, product: Product) -> DescriptionDraft:
        return self._first_working(lambda generator: generator.generate_seo(product))

    def _first_working(self, write: Callable[[SuggestionGenerator], DescriptionDraft]) -> DescriptionDraft:
        failures: list[str] = []
        for index, (name, generator) in enumerate(self._generators):
            try:
                draft = write(generator)
            except WriterError as e:
                failures.append(f"{name}: {e}")
                continue
            except NETWORK_ERRORS:  # a writer that did not wrap its own network errors
                failures.append(f"{name}: network error")
                continue
            self.provider, self.model, self.fell_back = name, generator.model, index > 0
            return draft
        raise AllWritersFailed("All AI providers failed: " + "; ".join(failures))

    def report(self, console: Console) -> None:
        """Say which provider wrote the draft, and warn when it was not the first choice."""
        console.print(f"[bold]Written by:[/bold] {self.provider}", highlight=False)
        if self.fell_back:
            console.print(f"[yellow]{FALLBACK_WARNING}[/yellow]")


def build_providers(
    factories: list[tuple[str, Callable[[], IntroWriter]]],
    warn: Callable[[str], None],
    only: str | None = None,
) -> list[tuple[str, IntroWriter]]:
    """Build the providers in order, skipping (with a warning) those without a key.

    With `only`, build just that provider and let its error through: forcing a provider
    means no fallback, so a missing key is an error, not a skip.
    """
    if only is not None:
        return [(name, factory()) for name, factory in factories if name == only]
    providers: list[tuple[str, IntroWriter]] = []
    for name, factory in factories:
        try:
            providers.append((name, factory()))
        except WriterError as e:
            warn(f"Skipping {name}: {e}")
    if not providers:
        raise WriterError("No AI provider is configured; set GEMINI_API_KEY or GROQ_API_KEY in .env")
    return providers
