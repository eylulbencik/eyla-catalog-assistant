import pytest

from eyla.fallback import AllWritersFailed, FallbackWriter, build_fallback_writer
from eyla.gemini_writer import GeminiError
from eyla.retry import WriterError


class Ok:
    def __init__(self, name, text="text"):
        self.name, self.text, self.calls = name, text, 0

    def write_intro(self, product, prompt):
        self.calls += 1
        return f"{self.name}-intro"

    def write_short(self, product, prompt):
        self.calls += 1
        return f"{self.name}-short"


class Down:
    def __init__(self, name, short_works=False):
        self.name, self.short_works, self.calls = name, short_works, 0

    def write_intro(self, product, prompt):
        self.calls += 1
        raise WriterError(f"{self.name} is down")

    def write_short(self, product, prompt):
        self.calls += 1
        if self.short_works:
            return f"{self.name}-short"
        raise WriterError(f"{self.name} is down")


def test_first_writer_is_used_and_second_is_untouched():
    a, b = Ok("a"), Ok("b")
    assert FallbackWriter([a, b]).write_intro(None, "p") == "a-intro"
    assert b.calls == 0


def test_falls_back_to_the_second_writer_when_the_first_fails():
    a, b = Down("a"), Ok("b")
    assert FallbackWriter([a, b]).write_intro(None, "p") == "b-intro"
    assert a.calls == 1 and b.calls == 1


def test_all_failing_gives_a_clear_error_naming_every_provider():
    writer = FallbackWriter([Down("a"), Down("b")])
    with pytest.raises(AllWritersFailed) as e:
        writer.write_short(None, "p")
    message = str(e.value)
    assert "a: a is down" in message and "b: b is down" in message
    assert isinstance(e.value, WriterError)


def test_provider_that_produced_each_text_is_recorded():
    writer = FallbackWriter([Down("a", short_works=True), Ok("b")])
    writer.write_intro(None, "p")
    writer.write_short(None, "p")
    assert writer.providers == {"intro": "b", "short": "a"}
    assert writer.summary == "intro: b, short: a"


def test_summary_is_one_name_when_one_provider_wrote_everything():
    writer = FallbackWriter([Ok("a")])
    writer.write_intro(None, "p")
    writer.write_short(None, "p")
    assert writer.summary == "a"


def test_non_writer_errors_are_not_swallowed():
    class Broken:
        name = "broken"

        def write_intro(self, product, prompt):
            raise KeyError("bug")

    with pytest.raises(KeyError):
        FallbackWriter([Broken(), Ok("b")]).write_intro(None, "p")


def test_provider_with_missing_key_is_skipped_with_a_warning():
    warnings: list[str] = []

    def missing():
        raise GeminiError("Missing variable in .env: GEMINI_API_KEY")

    writer = build_fallback_writer([("gemini", missing), ("fake", lambda: Ok("fake"))], warnings.append)
    assert writer.write_intro(None, "p") == "fake-intro"
    assert len(warnings) == 1
    assert "gemini" in warnings[0] and "GEMINI_API_KEY" in warnings[0]


def test_no_configured_provider_is_an_error():
    def missing():
        raise GeminiError("Missing variable in .env: GEMINI_API_KEY")

    with pytest.raises(WriterError, match="No LLM provider"):
        build_fallback_writer([("gemini", missing)], lambda _: None)
