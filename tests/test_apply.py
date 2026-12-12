import sqlite3
from pathlib import Path

import pytest
from rich.console import Console

from eyla.apply import Outcome, apply_description, normalize_html, to_html
from eyla.backup import BackupStore
from eyla.generator import FakeIntroWriter, SuggestionGenerator
from eyla.models import Product
from eyla.woo_client import WooClient

CONFIG_DIR = Path(__file__).resolve().parents[1] / "config"


def make_product(description: str) -> Product:
    return Product(
        id=7, name="Test", status="publish", price=None, categories=[], stone_types=[],
        bracelet_sizes=[], necklace_lengths=[], clasp_types=[], extension_chain=[],
        image_urls=[], description=description,
    )


class FakeClient:
    """No network. Records every write and every call, in order."""

    def __init__(self, events: list, stored: str = "<p>old</p>", normalize=None) -> None:
        self.events = events
        self.stored = stored
        self.writes: list[tuple[int, str]] = []
        self._normalize = normalize or (lambda s: s)

    def get_product(self, product_id: int) -> Product:
        return make_product(self.stored)

    def update_description(self, product_id: int, html: str) -> None:
        self.events.append("write")
        self.writes.append((product_id, html))
        self.stored = self._normalize(html)


class RecordingStore:
    def __init__(self, events: list, fail: bool = False) -> None:
        self.events = events
        self.fail = fail
        self.saved: list[tuple[int, dict]] = []

    def save(self, product_id: int, fields: dict[str, str]) -> None:
        if self.fail:
            raise sqlite3.OperationalError("disk full")
        self.events.append("backup")
        self.saved.append((product_id, fields))


class BannedWriter:
    def write_intro(self, product, prompt):
        return "Bu taş kusurlu görünebilir."


def generator(writer=None) -> SuggestionGenerator:
    return SuggestionGenerator(
        CONFIG_DIR / "description_template.json",
        CONFIG_DIR / "banned_phrases.json",
        writer or FakeIntroWriter(),
    )


def run(client, store, *, write=True, answer="y", writer=None):
    asked: list[str] = []

    def ask(prompt: str) -> str:
        asked.append(prompt)
        return answer

    outcome = apply_description(
        client, generator(writer), store, 7,
        write=write, ask=ask, console=Console(file=open("/dev/null", "w"), width=120),
    )
    return outcome, asked


def test_dry_run_never_writes_or_asks():
    events: list = []
    client, store = FakeClient(events), RecordingStore(events)
    outcome, asked = run(client, store, write=False)
    assert outcome is Outcome.DRY_RUN
    assert client.writes == [] and store.saved == [] and asked == []


@pytest.mark.parametrize("answer", ["n", "", "N", "yes please", "  "])
def test_anything_but_y_never_writes(answer):
    events: list = []
    client, store = FakeClient(events), RecordingStore(events)
    outcome, asked = run(client, store, answer=answer)
    assert outcome is Outcome.DECLINED
    assert asked == ["Write to the store? [y/N] "]
    assert client.writes == [] and store.saved == []


def test_backup_happens_before_write():
    events: list = []
    client, store = FakeClient(events), RecordingStore(events)
    outcome, _ = run(client, store)
    assert outcome is Outcome.WRITTEN
    assert events == ["backup", "write"]
    assert store.saved[0][1]["description"] == "<p>old</p>"


def test_failed_backup_blocks_write():
    events: list = []
    client, store = FakeClient(events), RecordingStore(events, fail=True)
    outcome, _ = run(client, store)
    assert outcome is Outcome.BACKUP_FAILED
    assert client.writes == []


def test_banned_hits_block_write_and_do_not_ask():
    events: list = []
    client, store = FakeClient(events), RecordingStore(events)
    outcome, asked = run(client, store, writer=BannedWriter())
    assert outcome is Outcome.BANNED
    assert client.writes == [] and store.saved == [] and asked == []


def test_verification_mismatch_is_reported():
    events: list = []
    client = FakeClient(events, normalize=lambda s: s + "<!-- changed -->")
    outcome, _ = run(client, RecordingStore(events))
    assert outcome is Outcome.MISMATCH


def test_to_html_escapes_and_keeps_paragraphs():
    assert to_html("a & b\nc\n\nd") == "<p>a &amp; b<br>c</p>\n<p>d</p>"


def test_woo_client_sends_only_description_key():
    import httpx

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"id": 7})

    client = WooClient("https://shop.example", "u", "p")
    client._http = httpx.Client(base_url="https://shop.example", transport=httpx.MockTransport(handler))
    client.update_description(7, "<p>x</p>")
    assert len(seen) == 1
    assert seen[0].method == "PUT"
    assert seen[0].url.path == "/wp-json/wc/v3/products/7"
    import json
    assert json.loads(seen[0].content) == {"description": "<p>x</p>"}


def test_normalize_ignores_newlines_between_paragraphs_and_trailing_newline():
    assert normalize_html("<p>a</p>\n<p>b</p>\n") == normalize_html("<p>a</p><p>b</p>")


def test_normalize_treats_emoji_entity_like_emoji():
    assert normalize_html("<p>kargoda &#127769; &amp; hazır</p>") == normalize_html("<p>kargoda 🌙 & hazır</p>")


def test_normalize_treats_self_closing_br_like_br():
    assert normalize_html("<p>a<br />b</p>") == normalize_html("<p>a<br>b</p>")


def test_normalize_keeps_real_text_differences():
    assert normalize_html("<p>a</p>") != normalize_html("<p>b</p>")


def test_wordpress_reformatting_is_not_a_mismatch():
    events: list = []
    wp = lambda s: s.replace("<br>", "<br />").replace("</p>\n<p>", "</p>\n\n<p>") + "\n"
    client = FakeClient(events, normalize=wp)
    outcome, _ = run(client, RecordingStore(events))
    assert outcome is Outcome.WRITTEN


def test_real_mismatch_prints_a_diff():
    import io

    events: list = []
    client = FakeClient(events, normalize=lambda s: s.replace("kargoda", "KARGODA"))
    buf = io.StringIO()
    outcome = apply_description(
        client, generator(), RecordingStore(events), 7,
        write=True, ask=lambda _: "y", console=Console(file=buf, width=200),
    )
    assert outcome is Outcome.MISMATCH
    assert "sent (normalized)" in buf.getvalue() and "KARGODA" in buf.getvalue()
