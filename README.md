# Eyla Catalog Assistant

## Problem
I built and maintain the e-commerce website (WordPress + WooCommerce) for my mother's handmade jewelry business, where she uploads each piece with a name, photos, price and stone type. Writing descriptions, tags, SEO fields and image alt text for every product is tedious and time-consuming for her, so these fields usually stay empty, which hurts both search visibility and sales. This tool will read products from the WooCommerce REST API, draft these texts in her own writing style, back up each product before any change, and never touch factual fields like price, stone type, size or stock.

## What it does now
- Reads products **read-only** from the WooCommerce REST API into a frozen Pydantic `Product` model.
- Warns about missing attributes per category.
- Builds a description draft from `config/description_template.json`: fixed blocks, spec lines from product attributes, and an LLM-written intro.
- Flags banned phrases from `config/banned_phrases.json`, using Turkish-aware case folding and suffix matching.

## Design
- `IntroWriter` is a `Protocol` and is injected into the generator, so the LLM provider can be swapped without touching the rest of the code.
- `FakeIntroWriter` returns deterministic text, so tests run without network or API calls.
- The tool never changes price, stock, size or stone type.

## Setup
```bash
uv sync
cp .env.example .env   # then fill in the values
uv run eyla
uv run pytest
```

## Roadmap (all planned, none implemented yet)
- Real LLM intro writer
- SQLite backup of old values
- Write text fields back to WooCommerce after review
- Measure how much mom edits the drafts, by diff
