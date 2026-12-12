import sqlite3

from eyla.backup import BackupStore

OLD = {"description": "old text", "short_description": "old short", "tags": '["a"]'}
NEW = {"description": "new text", "short_description": "new short", "tags": '["a", "b"]'}


def test_save_then_latest_returns_same_values(tmp_path):
    store = BackupStore(tmp_path / "b.sqlite")
    store.save(1, OLD)
    assert store.latest(1) == OLD


def test_second_save_makes_latest_return_newer_values(tmp_path):
    store = BackupStore(tmp_path / "b.sqlite")
    store.save(1, OLD)
    store.save(1, NEW)
    assert store.latest(1) == NEW


def test_old_rows_are_kept(tmp_path):
    db = tmp_path / "b.sqlite"
    store = BackupStore(db)
    store.save(1, OLD)
    store.save(1, NEW)
    with sqlite3.connect(db) as conn:
        count = conn.execute("SELECT COUNT(*) FROM backups WHERE product_id = ?", (1,)).fetchone()[0]
        old_values = {r[0] for r in conn.execute("SELECT old_value FROM backups")}
    conn.close()
    assert count == 6
    assert set(OLD.values()) <= old_values


def test_latest_is_per_product(tmp_path):
    store = BackupStore(tmp_path / "b.sqlite")
    store.save(1, OLD)
    store.save(2, NEW)
    assert store.latest(1) == OLD
    assert store.latest(3) == {}
