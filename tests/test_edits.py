import json

from eyla.edits import (
    FIELDS, LEGACY_PROVIDER, analyze_product, compare_field, normalize, parse_marker, summarize, summarize_by_field_provider, word_diff,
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
    assert parse_marker('{"fields": {"description": {"provider": "groq", "model": 3}, "x": 1}}') == {
        "fields": {"description": {"provider": "groq"}}
    }


def test_analyze_product_without_marker_is_none():
    assert analyze_product(make_product()) is None
    assert analyze_product(Product.model_validate({**make_product().model_dump(), "eyla_generated": "oops"})) is None


def new_marker(provider="groq", model="m", template="any-2", **kw):
    return {
        "description": "<p>bir iki</p>", "short_description": "<p>kısa</p>", "generated_at": "2026-12-13T09:30:05Z",
        "fields": {
            "description": {"provider": provider, "model": model},
            "short_description": {"provider": "template", "model": template},
        },
        **kw,
    }


def test_analyze_product_compares_each_field_with_its_own_provider():
    e = analyze_product(make_product(description="<p>bir üç</p>", short="kısa", marker=new_marker()))
    d, s = e.fields["description"], e.fields["short_description"]
    assert (d.provider, d.model) == ("groq", "m") and (s.provider, s.model) == ("template", "any-2")
    assert not d.unchanged and s.unchanged and not e.unchanged


def test_legacy_marker_gives_the_description_its_provider_and_the_short_one_unknown_legacy():
    marker = {"description": "<p>bir iki</p>", "short_description": "<p>kısa</p>", "provider": "gemini", "model": "g"}
    e = analyze_product(make_product(description="<p>bir iki</p>", short="kısa", marker=marker))
    assert (e.fields["description"].provider, e.fields["description"].model) == ("gemini", "g")
    assert (e.fields["short_description"].provider, e.fields["short_description"].model) == (LEGACY_PROVIDER, "")


def test_marker_without_any_provider_is_unknown():
    e = analyze_product(make_product(marker={"description": "a", "short_description": "b", "fields": {}}))
    assert {f.provider for f in e.fields.values()} == {"unknown"}


def test_summary_overall():
    def edit(pid, desc):
        return analyze_product(make_product(pid, description=desc, short="kısa", marker=new_marker(description="bir iki")))

    s = summarize([edit(1, "bir iki"), edit(2, ""), edit(3, "bir iki")])
    assert s.count == 3 and round(s.unchanged_pct, 1) == 66.7
    assert round(s.avg_edit_rate["description"], 3) == round(1 / 3, 3)
    assert s.avg_edit_rate["short_description"] == 0


def test_edits_group_by_field_and_provider_including_legacy():
    def edit(pid, provider, desc, legacy=False):
        marker = new_marker(provider, description="bir iki")
        if legacy:
            marker = {"description": "bir iki", "short_description": "kısa", "provider": provider}
        return analyze_product(make_product(pid, description=desc, short="kısa", marker=marker))

    edits = [edit(1, "gemini", "bir iki"), edit(2, "gemini", ""), edit(3, "groq", "bir iki"), edit(4, "gemini", "bir iki", legacy=True)]
    by = summarize_by_field_provider(edits)
    assert list(by) == [
        ("description", "gemini"), ("description", "groq"),
        ("short_description", "template"), ("short_description", LEGACY_PROVIDER),
    ]
    assert by[("description", "gemini")].count == 3 and round(by[("description", "gemini")].unchanged_pct, 1) == 66.7
    assert by[("description", "groq")].count == 1
    assert by[("short_description", "template")].count == 3 and by[("short_description", LEGACY_PROVIDER)].count == 1
    assert by[("short_description", "template")].avg_edit_rate == 0


def test_summary_of_nothing():
    assert summarize([]).count == 0 and set(summarize([]).avg_edit_rate) == set(FIELDS)
