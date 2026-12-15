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

## Automation
`.github/workflows/autofill.yml` runs `eyla autofill --limit 5` every 30 minutes (GitHub only runs schedules from the default branch). It runs the tests first and stops if they fail. Scheduled runs use `--write`. A manual run (Actions → Autofill → Run workflow) is a dry run unless the `write` box is ticked. Runs never overlap and are cut off after 10 minutes.

- **Draft-only rule:** autofill only touches products with status `draft` whose description and short description are both empty. Published products and products with any existing text are never changed. It also skips products with missing required attributes or banned phrases in the generated text, and re-checks a product right before writing in case it was edited meanwhile.
- **Short description:** built from templates in `config/short_description.json`, with no LLM: material terms (`tas-turu`), pearl shape (`inci-formu`, else a shape word in the name) and the category type fill one sentence, then ` 🐚` and the spec line. A product with an unknown material or type is skipped with a reason. Only the long-description intro is written by the LLM.
- **`_eyla_generated` marker:** every written product gets this meta key, a JSON value with the two texts, `generated_at` (UTC) and `fields`: `provider` and `model` per text (description: the LLM; short_description: provider `template`, model = the template id such as `any-2`). Old markers with one top-level `provider` still read: their short description shows as `unknown-legacy`. A product with the marker is never filled again, even if its text is later emptied. To let autofill redo a product, delete the meta key in WordPress.
- **Secrets:** set `WC_BASE_URL`, `WP_USERNAME`, `WP_APP_PASSWORD`, `GEMINI_API_KEY` and `GROQ_API_KEY` as repository secrets.
- **Locally:** `uv run eyla autofill` is a dry run; add `--write` to write, `--limit N` to cap how many products are written and `--id N` to target one product.
- **Measuring human edits:** `uv run eyla edits` (read-only) compares each marked product's generated texts with the current ones (HTML stripped, entities unescaped, whitespace collapsed) and prints edit % per field plus a summary, overall and per (field, provider). `--show ID` prints a colored word diff (removed red, added green); `--csv [PATH]` writes the rows (default `data/edits.csv`).

## Roadmap (all planned, none implemented yet)
- Real LLM intro writer
- SQLite backup of old values
- Write text fields back to WooCommerce after review
- Measure how much mom edits the drafts, by diff
