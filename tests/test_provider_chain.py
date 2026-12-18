"""Gemini -> Gemini lite -> Groq, publishing, and the structure guard."""

import json

import groq
import httpx
import pytest
from google.genai import errors as genai_errors
from rich.console import Console
from test_apply import FakeClient as ShopClient
from test_apply import RecordingStore
from test_apply import generator as single_generator
from test_autofill import FIXED_NOW, FakeClient, NamedWriter, NullStore, generator, make_product
from test_generator import named
from test_retry import REQ, gemini_with, groq_status, groq_with

import eyla
from eyla.apply import apply_description
from eyla.autofill import run_autofill
from eyla.drafts import DraftStore
from eyla.fallback import FallbackGenerator
from eyla.gemini_writer import DEFAULT_FALLBACK_MODEL, DEFAULT_MODEL, GeminiError, GeminiIntroWriter
from eyla.generator import SuggestionGenerator
from eyla.groq_writer import DEFAULT_MODEL as DEFAULT_GROQ_MODEL
from eyla.groq_writer import GroqError
from eyla.retry import WriterError

CONFIG_DIR = eyla.CONFIG_DIR


# --- provider chain ------------------------------------------------------------------------------

def test_providers_are_tried_main_then_lite_then_groq():
    assert list(eyla.PROVIDERS) == ["gemini", "gemini-lite", "groq"]


@pytest.fixture
def gemini_env(monkeypatch):
    monkeypatch.setattr("eyla.gemini_writer.load_dotenv", lambda: None)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    for name in ("GEMINI_MODEL", "GEMINI_FALLBACK_MODEL", "GEMINI_TEMPERATURE"):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize("value", [None, ""], ids=["unset", "empty"])
def test_the_lite_writer_works_without_the_fallback_variable(gemini_env, value):
    if value is not None:
        gemini_env.setenv("GEMINI_FALLBACK_MODEL", value)
    assert DEFAULT_FALLBACK_MODEL == "gemini-3.5-flash-lite"
    assert eyla.PROVIDERS["gemini-lite"]().model == DEFAULT_FALLBACK_MODEL
    assert eyla.PROVIDERS["gemini"]().model == DEFAULT_MODEL


def test_the_fallback_variable_picks_the_lite_model(gemini_env):
    gemini_env.setenv("GEMINI_FALLBACK_MODEL", "other-lite")
    assert GeminiIntroWriter.lite_from_env().model == "other-lite"
    assert GeminiIntroWriter.from_env().model == DEFAULT_MODEL


def test_env_example_names_the_default():
    example = (eyla.PROJECT_DIR / ".env.example").read_text(encoding="utf-8")
    assert f"GEMINI_FALLBACK_MODEL={DEFAULT_FALLBACK_MODEL}" in example.splitlines()


@pytest.mark.parametrize(
    ("make", "error", "raised"),
    [
        (gemini_with, lambda: genai_errors.APIError(429, {}), GeminiError),
        (groq_with, lambda: groq_status(groq.RateLimitError, 429), GroqError),
    ],
    ids=["gemini", "groq"],
)
def test_429_is_retried_only_once(make, error, raised):
    writer, calls, sleeps = make(*[error() for _ in range(4)])
    with pytest.raises(raised, match=r"HTTP 429 \(gave up after 1 retry\)"):
        writer.write_intro(None, "p")
    assert len(calls) == 2 and sleeps == [1]


def test_a_429_after_other_errors_still_gets_only_one_retry():
    codes = [503, 429, 429, 429]
    writer, calls, _ = gemini_with(*[genai_errors.APIError(code, {}) for code in codes])
    with pytest.raises(GeminiError, match="429"):
        writer.write_intro(None, "p")
    assert len(calls) == 3


def test_quota_on_the_main_model_falls_through_to_lite():
    main, main_calls, _ = gemini_with(*[genai_errors.APIError(429, {})] * 2)
    lite, lite_calls, _ = gemini_with("Sade bir tasarım.", "x", "x", "x")  # intro, then 3 short tries
    chain = FallbackGenerator([("gemini", single_generator(main)), ("gemini-lite", single_generator(lite))])
    draft = chain.generate(make_product())
    assert chain.provider == "gemini-lite" and draft.intro.startswith("Sade")
    assert len(main_calls) == 2 and len(lite_calls) == 4


@pytest.mark.parametrize("name", ["gemini-lite", "groq"])
def test_provider_flag_accepts_each_name(name):
    assert eyla._split_provider(["7", "--provider", name], "u", Console()) == (name, ["7"])


# --- publishing rule -----------------------------------------------------------------------------

def chain_ending_at(provider):
    class Down(NamedWriter):
        def write_intro(self, product, prompt):
            raise WriterError("quota")

    order = ["gemini", "gemini-lite", "groq"]
    return FallbackGenerator([
        (name, single_generator(NamedWriter() if name == provider else Down()))
        for name in order[: order.index(provider) + 1]
    ])


def autofill(provider, client, *, write=True):
    console = Console(record=True, width=200)
    result = run_autofill(
        client, chain_ending_at(provider), NullStore(), write=write, limit=10, console=console,
        missing_fields=lambda p: [], now=lambda: FIXED_NOW,
    )
    return result, console.export_text()


@pytest.mark.parametrize("provider", ["gemini", "gemini-lite", "groq"])
def test_autofill_writes_what_any_provider_wrote_and_records_it(provider):
    client = FakeClient([make_product(1)])
    result, _ = autofill(provider, client)
    assert result.written == 1 and not result.skipped
    fields = json.loads(client.writes[0][3][-1]["value"])["fields"]
    assert fields["description"] == {"provider": provider, "model": "test-model"}


@pytest.mark.parametrize("fresh_preview", [True, False], ids=["generated", "saved"])
def test_apply_still_warns_about_groq_and_asks(tmp_path, fresh_preview):
    drafts, asked = DraftStore(tmp_path), []
    chain = chain_ending_at("groq")

    def run(write):
        console = Console(record=True, width=200)
        apply_description(
            ShopClient([]), chain, RecordingStore([]), 7, write=write, console=console,
            ask=lambda q: asked.append(q) or "n", report=chain.report, drafts=drafts,
        )
        return console.export_text()

    if not fresh_preview:
        run(False)
    log = run(True)
    assert ("Using saved draft" in log) is not fresh_preview
    assert "Written by: groq" in log and "Fallback provider wrote this draft, read carefully." in log
    assert len(asked) == 1


# --- structure guard -----------------------------------------------------------------------------

STRUCTURES = ["iki katmanlı", "katmanlı", "çift sıra", "iki sıra", "üç sıra", "zincir"]


def build(writer=None) -> SuggestionGenerator:
    return single_generator(writer)


def violations(name, text) -> set[str]:
    return {phrase for _, phrase in build().find_wording_violations(named(name, "Ametist"), text)}


@pytest.mark.parametrize("phrase", STRUCTURES)
def test_a_structure_missing_from_the_name_is_a_violation(phrase):
    assert phrase in violations("Ametist Bileklik", f"Zarif {phrase} bir tasarım.")
    assert phrase in violations("Ametist Bileklik", f"{phrase.replace('i', 'İ').upper()} tasarım")


@pytest.mark.parametrize("phrase", STRUCTURES)
def test_a_structure_named_in_the_product_is_allowed(phrase):
    name = f"Ametist {phrase.replace('i', 'İ').upper()} Kolye"  # Turkish fold
    assert phrase not in violations(name, f"Zarif {phrase} bir tasarım.")


def test_only_the_named_structure_is_allowed():
    assert violations("Çift Sıra Kolye", "iki sıra taş") == {"iki sıra"}
    assert violations("Katmanlı Kolye", "iki katmanlı") == {"iki katmanlı"}
    assert violations("İki Katmanlı Kolye", "katmanlı yapısı") == set()


def test_structure_rule_is_in_both_prompts():
    generator, product = build(), named("Ametist Bileklik", "Ametist")
    for prompt in (generator.build_prompt(product), generator.build_metadesc_prompt(product, "k", "s")):
        assert "Never describe a structure that is not in the product name" in prompt
        assert all(f"'{phrase}'" in prompt for phrase in STRUCTURES)


class Scripted:
    def __init__(self, *texts):
        self.texts, self.prompts = list(texts), []

    def write_intro(self, product, prompt):
        if prompt.startswith(("Write the meta description", "Write the short")):
            return "x"
        self.prompts.append(prompt)
        return self.texts.pop(0) if len(self.texts) > 1 else self.texts[0]


def test_the_intro_is_regenerated_for_an_invented_structure():
    writer = Scripted("Çift sıra bir bileklik.", "Sade bir bileklik.")
    draft = build(writer).generate(named("Ametist Bileklik", "Ametist"))
    assert len(writer.prompts) == 2 and "forbidden wording: çift sıra" in writer.prompts[1]
    assert draft.banned_hits == []


def test_an_invented_structure_that_stays_blocks_the_write_after_three_retries():
    writer = Scripted("Katmanlı bir bileklik.")
    draft = build(writer).generate(named("Ametist Bileklik", "Ametist"))
    assert len(writer.prompts) == 4 and ("wording", "katmanlı") in draft.banned_hits


def test_the_meta_description_is_checked_for_structure():
    found = build().metadesc_problems(named("Ametist Bileklik", "Ametist"), "üç sıra ametist", "ametist", "")
    assert "forbidden wording: üç sıra" in found


# --- chain wording -------------------------------------------------------------------------------

NO_CHAIN_RULE = "Never describe the necklace as a chain"


def test_chain_wording_with_suffixes_is_a_violation_unless_the_name_has_it():
    assert violations("Ametist Kolye", "İnce zinciriyle zarif.") == {"zincir"}
    assert violations("Ametist ZİNCİRLİ Kolye", "İnce zinciriyle zarif.") == set()


def test_the_intro_prompt_forbids_calling_the_necklace_a_chain():
    generator = build()
    assert NO_CHAIN_RULE in generator.build_prompt(named("Ametist Kolye", "Ametist"))
    assert NO_CHAIN_RULE not in generator.build_prompt(named("Ametist Zincir Kolye", "Ametist"))


def test_an_extension_chain_attribute_does_not_allow_chain_wording_or_block_the_specs():
    product = named("Ametist Kolye", "Ametist").model_copy(update={"extension_chain": ["5 cm"]})
    draft = build(Scripted("Zincir detaylı bir kolye.", "Sade bir kolye.")).generate(product)
    assert "Uzatma zinciri: 5 cm" in draft.full_text and draft.banned_hits == []
    assert draft.intro.startswith("Sade")


def test_env_example_names_the_groq_default():
    example = (eyla.PROJECT_DIR / ".env.example").read_text(encoding="utf-8")
    assert DEFAULT_GROQ_MODEL == "openai/gpt-oss-120b"
    assert f"GROQ_MODEL={DEFAULT_GROQ_MODEL}" in example.splitlines()
