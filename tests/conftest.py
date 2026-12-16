import json
from pathlib import Path

import pytest

import eyla
import eyla.generator
from eyla.seo import SeoBuilder

SEO_CONFIG = Path(__file__).resolve().parents[1] / "config" / "seo.json"


@pytest.fixture(autouse=True)
def pinned_seo_config(monkeypatch, tmp_path_factory):
    """The brand and the category map are the owner's to edit, so tests use fixed ones.

    Everything else (limits, rules, examples) comes from the real config. The set category is listed
    last on purpose: which type wins must not depend on the order.
    """
    config = json.loads(SEO_CONFIG.read_text(encoding="utf-8"))
    config["brand"] = "Eyla"
    config["category_types"] = {"İnci Bileklik": "bileklik", "İnci Kolye": "kolye", "İnci Set": "set"}
    path = tmp_path_factory.mktemp("seo") / "seo.json"
    path.write_text(json.dumps(config, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(eyla.generator, "SeoBuilder", lambda _: SeoBuilder(path))


@pytest.fixture(autouse=True)
def temporary_drafts_dir(monkeypatch, tmp_path):
    """CLI tests must never write into the project's data/drafts."""
    monkeypatch.setattr(eyla, "DRAFTS_DIR", tmp_path / "drafts", raising=False)
