import io

import httpx2
import pytest
from rich.console import Console

from eyla.fallback import AllWritersFailed, FallbackGenerator, build_providers
from eyla.gemini_writer import GeminiError
from eyla.generator import SuggestionGenerator
from eyla.groq_writer import GroqError
from eyla.models import Product
from eyla.retry import WriterError
from pathlib import Path

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"
PRODUCT = Product(
    id=1, name="Test", status="publish", price=None, categories=[], stone_types=[],
    bracelet_sizes=[], necklace_lengths=[], clasp_types=[], extension_chain=[], image_urls=[],
)


class Writer:
    """Scripted provider: texts are "<name>-intro" / "<name>-short"; errors can be injected."""

    def __init__(self, name, intro_error=None, short_error=None):
        self.name, self.intro_error, self.short_error = name, intro_error, short_error
        self.intro_calls = self.short_calls = 0

    def write_intro(self, product, prompt):
        self.intro_calls += 1
        if self.intro_error:
            raise self.intro_error
        return f"{self.name}-intro"

    def write_short(self, product, prompt):
        self.short_calls += 1
        if self.short_error:
            raise self.short_error
        return f"{self.name}-short"


def chain(*writers) -> FallbackGenerator:
    return FallbackGenerator([
        (w.name, SuggestionGenerator(CONFIG_DIR / "description_template.json", CONFIG_DIR / "banned_phrases.json", w))
        for w in writers
    ])


def test_first_provider_writes_the_whole_draft_and_second_is_untouched():
    a, b = Writer("a"), Writer("b")
    c = chain(a, b)
    draft = c.generate(PRODUCT)
    assert draft.intro.startswith("a-intro") and "a-short" in draft.short_description
    assert (c.provider, c.fell_back) == ("a", False)
    assert b.intro_calls == 0 and b.short_calls == 0


def test_failure_in_the_short_description_regenerates_the_whole_draft_with_the_next_provider():
    a = Writer("a", short_error=WriterError("short down"))
    b = Writer("b")
    c = chain(a, b)
    draft = c.generate(PRODUCT)
    assert a.intro_calls == 1 and a.short_calls == 1  # a wrote an intro, then failed on the short text
    assert draft.intro.startswith("b-intro")  # ...but none of a's text is used
    assert "b-short" in draft.short_description
    assert "a-" not in draft.full_text + draft.short_description
    assert (c.provider, c.fell_back) == ("b", True)


def test_failure_in_the_intro_moves_on_too():
    c = chain(Writer("a", intro_error=WriterError("down")), Writer("b"))
    assert c.generate(PRODUCT).intro.startswith("b-intro")
    assert c.provider == "b"


def test_raw_network_error_moves_on_to_the_next_provider():
    c = chain(Writer("a", intro_error=httpx2.ConnectError("dns")), Writer("b"))
    assert c.generate(PRODUCT).intro.startswith("b-intro")


def test_all_failing_gives_one_clear_error_naming_every_provider():
    c = chain(
        Writer("gemini", intro_error=httpx2.ConnectError("dns")),
        Writer("groq", short_error=WriterError("network error")),
    )
    with pytest.raises(AllWritersFailed) as e:
        c.generate(PRODUCT)
    assert str(e.value) == "All AI providers failed: gemini: network error; groq: network error"
    assert isinstance(e.value, WriterError)


def test_programming_errors_are_not_swallowed():
    with pytest.raises(KeyError):
        chain(Writer("a", intro_error=KeyError("bug")), Writer("b")).generate(PRODUCT)


def report_text(c: FallbackGenerator) -> str:
    buf = io.StringIO()
    c.report(Console(file=buf, force_terminal=True, color_system="standard", width=200))
    return buf.getvalue()


def test_report_names_the_provider_once_and_warns_in_yellow_on_fallback():
    c = chain(Writer("a", intro_error=WriterError("down")), Writer("b"))
    c.generate(PRODUCT)
    out = report_text(c)
    assert out.count("Written by:") == 1 and "b" in out
    assert "Fallback provider wrote this draft, read carefully." in out
    assert "\x1b[33m" in out  # yellow


def test_report_has_no_warning_when_the_first_provider_wrote_it():
    c = chain(Writer("a"), Writer("b"))
    c.generate(PRODUCT)
    out = report_text(c)
    assert "Written by:" in out and "Fallback" not in out


# --- building the provider list ----------------------------------------------------------------

def missing_gemini():
    raise GeminiError("Missing variable in .env: GEMINI_API_KEY")


def test_provider_with_missing_key_is_skipped_with_a_warning():
    warnings: list[str] = []
    providers = build_providers([("gemini", missing_gemini), ("groq", lambda: Writer("groq"))], warnings.append)
    assert [name for name, _ in providers] == ["groq"]
    assert len(warnings) == 1 and "gemini" in warnings[0] and "GEMINI_API_KEY" in warnings[0]


def test_no_configured_provider_is_an_error():
    with pytest.raises(WriterError, match="No AI provider is configured"):
        build_providers([("gemini", missing_gemini)], lambda _: None)


def test_forcing_a_provider_builds_only_that_one():
    built: list[str] = []

    def factory(name):
        def make():
            built.append(name)
            return Writer(name)
        return make

    providers = build_providers([("gemini", factory("gemini")), ("groq", factory("groq"))], lambda _: None, only="groq")
    assert [name for name, _ in providers] == ["groq"] and built == ["groq"]


def test_forcing_a_provider_with_a_missing_key_is_an_error_not_a_skip():
    def missing_groq():
        raise GroqError("Missing variable in .env: GROQ_API_KEY")

    with pytest.raises(GroqError, match="GROQ_API_KEY"):
        build_providers([("gemini", lambda: Writer("gemini")), ("groq", missing_groq)], lambda _: None, only="groq")
