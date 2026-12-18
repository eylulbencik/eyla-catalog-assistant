"""Saved drafts: `apply --write` writes what the last preview showed."""

from datetime import UTC, datetime

import pytest
from rich.console import Console
from test_apply import FakeClient, RecordingStore, generator, make_product

from eyla.apply import Outcome, apply_description
from eyla.drafts import DraftStore, fingerprint
from eyla.models import Product

NOW = datetime(2026, 12, 16, 9, 30, tzinfo=UTC)


class CountingWriter:
    """A different intro on every call, so the written text tells which generation it was."""

    def __init__(self) -> None:
        self.calls = 0

    def write_intro(self, product, prompt):
        if prompt.startswith("Write the short"):  # not a generation of its own
            return "Sade bir cümle."
        self.calls += 1
        return f"Sade tasarım {self.calls}."


class Shop(FakeClient):
    def __init__(self) -> None:
        super().__init__([])
        self.changes: dict = {}

    def get_product(self, product_id):
        return super().get_product(product_id).model_copy(update=self.changes)


@pytest.fixture
def shop(tmp_path):
    client, writer, drafts = Shop(), CountingWriter(), DraftStore(tmp_path / "drafts")

    def run(*, write=True, answer="y", fresh=False, provider=None, writer_override=None, store=None):
        console = Console(record=True, width=200)
        gen = generator(writer_override or writer)
        outcome = apply_description(
            client, gen, store or RecordingStore([]), 7, write=write, ask=lambda _: answer,
            console=console, drafts=drafts, fresh=fresh, wanted_provider=provider, now=lambda: NOW,
        )
        return outcome, console.export_text()

    return client, writer, drafts, run


def written(client) -> str:
    return client.writes[-1][1]


def test_dry_run_saves_the_draft(shop):
    client, _, drafts, run = shop
    run(write=False)
    saved = drafts.load(client.get_product(7))
    assert saved.draft.intro.startswith("Sade tasarım 1.")
    assert saved.created_at == NOW and saved.fingerprint == fingerprint(client.get_product(7))


def test_saved_draft_is_reused(shop):
    client, writer, _, run = shop
    run(write=False)
    outcome, log = run()
    assert outcome is Outcome.WRITTEN and writer.calls == 1
    assert "Sade tasarım 1." in written(client)
    assert "Using saved draft from 2026-12-16 09:30 UTC" in log


@pytest.mark.parametrize(
    "change",
    [
        {"name": "Yeni ad"}, {"categories": ["Kolye"]}, {"metal": ["Çelik"]},
        {"date_modified": "2026-12-16T10:00:00"},
    ],
    ids=["name", "categories", "attribute", "date_modified"],
)
def test_a_changed_product_gets_a_new_draft_and_is_still_confirmed(shop, change):
    client, writer, _, run = shop
    run(write=False)
    client.changes = change
    outcome, log = run(answer="n")
    assert outcome is Outcome.DECLINED and writer.calls == 2 and client.writes == []
    assert "the product changed" in log and "Using saved draft" not in log


def test_missing_draft_is_said_and_generated(shop):
    _, writer, _, run = shop
    _, log = run()
    assert writer.calls == 1 and "No saved draft" in log


def test_fresh_regenerates(shop):
    client, writer, _, run = shop
    run(write=False)
    _, log = run(fresh=True)
    assert writer.calls == 2 and "Sade tasarım 2." in written(client) and "--fresh" in log


def test_a_declined_new_draft_replaces_the_saved_one(shop):
    client, writer, _, run = shop
    run(write=False)
    run(fresh=True, answer="n")
    run()
    assert writer.calls == 2 and "Sade tasarım 2." in written(client)


def test_file_is_deleted_after_a_write(shop):
    _, _, drafts, run = shop
    run(write=False)
    assert drafts.path(7).exists()
    run()
    assert not drafts.path(7).exists()


def test_file_is_kept_when_declined_or_backup_fails(shop):
    _, _, drafts, run = shop
    run(write=False)
    run(answer="n")
    assert drafts.path(7).exists()
    run(store=RecordingStore([], fail=True))
    assert drafts.path(7).exists()


def test_a_draft_with_banned_phrases_is_not_kept(shop):
    class Banned:
        def write_intro(self, product, prompt):
            return "Bu taş kusurlu görünebilir."

    _, _, drafts, run = shop
    run(write=False)
    outcome, _ = run(write=False, writer_override=Banned())
    assert outcome is Outcome.BANNED and not drafts.path(7).exists()


def test_an_unreadable_file_is_said_and_replaced(shop):
    _, writer, drafts, run = shop
    drafts.path(7).parent.mkdir(parents=True)
    drafts.path(7).write_text("{not json", encoding="utf-8")
    _, log = run()
    assert writer.calls == 1 and "could not be read" in log


def test_another_forced_provider_regenerates(shop):
    _, writer, _, run = shop
    run(write=False)
    _, log = run(provider="groq", answer="n")
    assert writer.calls == 2 and "not from groq" in log


def test_date_modified_is_read_from_the_api():
    data = {"id": 1, "name": "P", "status": "draft", "date_modified": "2026-12-16T10:00:00"}
    assert Product.from_api(data).date_modified == "2026-12-16T10:00:00"
    assert make_product("").date_modified == ""
