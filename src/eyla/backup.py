import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from eyla.models import Product
from eyla.seo import YOAST_KEYS

_SCHEMA = """
CREATE TABLE IF NOT EXISTS backups (
    id INTEGER PRIMARY KEY,
    product_id INTEGER NOT NULL,
    field TEXT NOT NULL,
    old_value TEXT,
    backed_up_at TEXT NOT NULL
)
"""


def backup_fields(product: Product) -> dict[str, str]:
    """The fields we will write later, Yoast ones under their meta keys. The name is deliberately not included."""
    return {
        "description": product.description,
        "short_description": product.short_description,
        "tags": json.dumps(product.tags, ensure_ascii=False),
        **{key: product.yoast.get(name, "") for name, key in YOAST_KEYS.items()},
    }


class BackupStore:
    """Append-only SQLite history of product text fields."""

    def __init__(self, db_path: Path) -> None:
        self._db_path = db_path
        with closing(self._connect()) as conn, conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self._db_path)

    def save(self, product_id: int, fields: dict[str, str]) -> None:
        """Insert one row per field, all in a single transaction."""
        now = datetime.now(UTC).isoformat()
        rows = [(product_id, field, value, now) for field, value in fields.items()]
        with closing(self._connect()) as conn, conn:  # `with conn` commits or rolls back
            conn.executemany(
                "INSERT INTO backups (product_id, field, old_value, backed_up_at) VALUES (?, ?, ?, ?)",
                rows,
            )

    def latest(self, product_id: int) -> dict[str, str]:
        """The newest saved value of each field (highest id wins, so same-instant saves are safe)."""
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT field, old_value FROM backups WHERE id IN "
                "(SELECT MAX(id) FROM backups WHERE product_id = ? GROUP BY field)",
                (product_id,),
            ).fetchall()
        return dict(rows)
