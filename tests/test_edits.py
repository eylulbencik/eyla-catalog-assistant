import json

from eyla.edits import (
    FIELDS, analyze_product, compare_field, normalize, parse_marker, summarize, summarize_by_provider, word_diff,
)
from eyla.models import Product


def make_product(pid=1, description="", short="", marker=None, **kw) -> Product:
    return Product(
        id=pid, name=f"P{pid}", status="publish", price=None, categories=[], stone_types=[],
        bracelet_sizes=[], necklace_lengths=[], clasp_types=[], extension_chain=[], image_urls=[],
        description=description, short_description=short,
        eyla_generated=None if marker is None else json.dumps(marker), **kw,
    )


def test_identical_texts_are_zero_percent():
    r = compare_field("Zarif bir kolye.", "Zarif bir kolye.")
    assert r.edit_rate == 0 and r.similarity == 1 and r.unchanged
    assert (r.words_added, r.words_removed) == (0, 0)


def test_html_only_differences_are_zero_percent():
    r = compare_field("<p>Zarif &amp; şık</p>\n<p>kolye<br>seti</p>", "Zarif & şık   kolye seti")
    assert r.edit_rate == 0 and r.unchanged


def test_one_word_changed():
    r = compare_field("Zarif bir kolye", "Zarif bir bileklik")
    assert not r.unchanged and 0 < r.edit_rate < 1
    assert (r.words_added, r.words_removed) == (1, 1)


def test_empty_current_text_is_fully_edited():
    r = compare_field("<p>Zarif bir kolye</p>", "")
    assert r.edit_rate == 1 and r.similarity == 0 and not r.unchanged
    assert (r.words_added, r.words_removed) == (0, 3)


def test_both_empty_is_unchanged():
    assert compare_field("", "<p></p>").unchanged


def test_normalize_keeps_angle_text_that_was_escaped():
    assert normalize("<p>1 &lt; 2</p>") == "1 < 2"


def test_word_diff_segments():
    assert word_diff("a b c", "a x c") == [("equal", "a"), ("removed", "b"), ("added", "x"), ("equal", "c")]


def test_parse_marker_rejects_garbage():
    assert parse_marker("not json") is None and parse_marker("[1]") is None
    assert parse_marker('{"provider": "groq", "n": 3}') == {"provider": "groq"}


def test_analyze_product_without_marker_is_none():
    assert analyze_product(make_product()) is None
    assert analyze_product(Product.model_validate({**make_product().model_dump(), "eyla_generated": "oops"})) is None


def test_analyze_product_compares_each_field():
    marker = {"description": "<p>bir iki</p>", "short_description": "<p>kısa</p>", "provider": "groq", "model": "m"}
    e = analyze_product(make_product(description="<p>bir üç</p>", short="kısa", marker=marker))
    assert e.provider == "groq" and e.model == "m"
    assert not e.fields["description"].unchanged and e.fields["short_description"].unchanged
    assert not e.unchanged


def test_summary_overall_and_by_provider():
    def edit(pid, provider, desc):
        marker = {"description": "bir iki", "short_description": "kısa", "provider": provider}
        return analyze_product(make_product(pid, description=desc, short="kısa", marker=marker))

    edits = [edit(1, "gemini", "bir iki"), edit(2, "gemini", ""), edit(3, "groq", "bir iki")]
    s = summarize(edits)
    assert s.count == 3 and round(s.unchanged_pct, 1) == 66.7
    assert round(s.avg_edit_rate["description"], 3) == round(1 / 3, 3)
    assert s.avg_edit_rate["short_description"] == 0
    by = summarize_by_provider(edits)
    assert list(by) == ["gemini", "groq"] and by["gemini"].count == 2 and by["gemini"].unchanged_pct == 50


def test_summary_of_nothing():
    assert summarize([]).count == 0 and set(summarize([]).avg_edit_rate) == set(FIELDS)
