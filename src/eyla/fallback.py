from collections.abc import Callable

from eyla.generator import IntroWriter
from eyla.models import Product
from eyla.retry import NETWORK_ERRORS, WriterError


class AllWritersFailed(WriterError):
    """Every configured provider failed (each one after its own retries)."""


class FallbackWriter:
    """Implements the IntroWriter protocol over several providers, tried in order.

    Moves to the next provider only when one raises WriterError, which a provider does after
    its own retries are used up. Records which provider produced each text.
    """

    def __init__(self, writers: list[IntroWriter]) -> None:
        self._writers = writers
        self.providers: dict[str, str] = {}

    @staticmethod
    def _name(writer: IntroWriter) -> str:
        return getattr(writer, "name", type(writer).__name__)

    def write_intro(self, product: Product, prompt: str) -> str:
        return self._try("intro", lambda w: w.write_intro(product, prompt))

    def write_short(self, product: Product, prompt: str) -> str:
        return self._try("short", lambda w: w.write_short(product, prompt))

    def _try(self, kind: str, call: Callable[[IntroWriter], str]) -> str:
        failures: list[str] = []
        for writer in self._writers:
            try:
                text = call(writer)
            except WriterError as e:
                failures.append(f"{self._name(writer)}: {e}")
                continue
            except NETWORK_ERRORS:  # a writer that did not wrap its own network errors
                failures.append(f"{self._name(writer)}: network error")
                continue
            self.providers[kind] = self._name(writer)
            return text
        raise AllWritersFailed("All AI providers failed: " + "; ".join(failures or ["none configured"]))

    @property
    def summary(self) -> str:
        """"gemini", or "intro: groq, short: gemini" when two providers wrote the two texts."""
        names = set(self.providers.values())
        if len(names) <= 1:
            return ", ".join(names)
        return ", ".join(f"{kind}: {name}" for kind, name in self.providers.items())


def build_fallback_writer(
    factories: list[tuple[str, Callable[[], IntroWriter]]], warn: Callable[[str], None]
) -> FallbackWriter:
    """Build each provider; skip (with a warning) those that cannot be configured, e.g. no key."""
    writers: list[IntroWriter] = []
    for name, factory in factories:
        try:
            writers.append(factory())
        except WriterError as e:
            warn(f"Skipping {name}: {e}")
    if not writers:
        raise WriterError("No LLM provider is configured; set GEMINI_API_KEY or GROQ_API_KEY in .env")
    return FallbackWriter(writers)
