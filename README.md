# Eyla Catalog Assistant

## Problem
I built and maintain the e-commerce website (WordPress + WooCommerce) for my mother's handmade jewelry business, where she uploads each piece with a name, photos, price and stone type. Writing descriptions, tags, SEO fields and image alt text for every product is tedious and time-consuming for her, so these fields usually stay empty, which hurts both search visibility and sales. This tool will read products from the WooCommerce REST API, draft these texts in her own writing style, back up each product before any change, and never touch factual fields like price, stone type, size or stock.

## What it does now
- Reads products **read-only** from the WooCommerce REST API into a frozen Pydantic `Product` model.
- Warns about missing attributes per category.
- Builds a description draft from `config/description_template.json`: fixed blocks, spec lines from product attributes, and an LLM-written intro.
- Builds the Yoast SEO fields (see below).
- Flags banned phrases from `config/banned_phrases.json`, using Turkish-aware case folding and suffix matching.

## Design
- `IntroWriter` is a `Protocol` and is injected into the generator, so the LLM provider can be swapped without touching the rest of the code.
- `FakeIntroWriter` returns deterministic text, so tests run without network or API calls.
- The tool never changes price, stock, size or stone type.

## AI providers
Each draft is written by one provider from start to finish. The chain is:

| `--provider` | Model (override) | When it is used |
|---|---|---|
| `gemini` | `gemini-3.8-flash` (`GEMINI_MODEL`) | first choice |
| `gemini-lite` | `gemini-3.5-flash-lite` (`GEMINI_FALLBACK_MODEL`) | the main model failed; free-tier quotas are per model |
| `groq` | `openai/gpt-oss-120b` (`GROQ_MODEL`) | both Gemini models failed |

Server errors, network errors and timeouts are retried 3 times before moving on; HTTP 429 (quota) only once. `--provider` forces one provider, without fallback. Both Gemini writers use `GEMINI_API_KEY`.

**Structure words:** `iki katmanlı`, `katmanlı`, `çift sıra`, `iki sıra`, `üç sıra` and `zincir` (chain) may appear in generated text only if the product name contains them (`structure_guard` in `config/description_template.json`).

## Provider choice
Gemini main → Gemini lite → Groq `gpt-oss-120b`.

The Groq model was compared on 4 products (52540, 52573, 52588, 52526):

| Model | Result |
|---|---|
| `gpt-oss-20b` | returned empty responses |
| `qwen3.8-27b` | repeated the same template across products |
| `gpt-oss-120b` | most natural Turkish, but once invented a chain detail, now blocked by a guard |

Since `gpt-oss-120b` passed, `autofill --write` publishes its text like Gemini's. Provider and model are recorded per field in `_eyla_generated`, so `eyla edits` can compare them, and `apply` still warns when a fallback provider wrote a draft.

## Setup
```bash
uv sync
cp .env.example .env   # then fill in the values
uv run eyla
uv run pytest
```

## Automation
`.github/workflows/autofill.yml` runs `eyla autofill --limit 5` every 30 minutes (GitHub only runs schedules from the default branch). It runs the tests first and stops if they fail. Scheduled runs use `--write`. A manual run (Actions → Autofill → Run workflow) is a dry run unless the `write` box is ticked. Runs never overlap and are cut off after 10 minutes.

- **Saved drafts:** `eyla draft <id>` and `eyla apply <id>` save the draft to `data/drafts/<id>.json`. `apply <id> --write` shows and writes that draft, after the usual y/N, while the product's name, categories, attributes and modification date are unchanged; otherwise it says why and generates a new one. `--fresh` forces a new one, and is also needed after editing the config files, which are not part of that check. The file is deleted after a verified write. Autofill does not use saved drafts.
- **SEO only:** `eyla seo <id>` fills only the empty Yoast fields (keyphrase, title, meta description) of a published or draft product; `eyla seo --all-missing [--limit N]` lists every product with an empty one and works through them by id, 5 by default (products with nothing that can be filled do not count). It is a dry run unless `--write` is given, which asks y/N per product, backs up the old values, sends only `meta_data`, and re-fetches to verify. Descriptions are never sent. `--fresh`, `--provider` and saved drafts (`data/drafts/seo/`) work as in `apply`; Fallback providers' output is shown with a warning before the y/N. The new fields are merged into `_eyla_generated`. A marker holding only SEO fields does not stop autofill from filling that product's texts later.
- **Draft-only rule:** autofill only touches products with status `draft` whose description and short description are both empty. Published products and products with any existing text are never changed. It also skips products with missing required attributes or banned phrases in the generated text, and re-checks a product right before writing in case it was edited meanwhile.
- **Short description:** one sentence written by the LLM (the same provider that wrote the intro) from the same facts: material phrase, pearl shape and pendant shape (names like `Barok Uçlu ...` give "barok inci uçlu"), product type and series name. Code checks it (one sentence, at most 120 characters, ends with an emoji, does not start with "Bu", names the material and type and the pendant shape, ends with a simple-present verb and never -yor, no banned phrases, at most two praise adjectives) and asks again, up to 3 tries. If all fail, the template sentence from `config/short_description.json` is used. The spec line (` · ` separated materials, metal and sizes) is always built by code. A product with an unknown material or type is skipped with a reason.
- **Yoast SEO:** `_yoast_wpseo_focuskw` (lowercase "<main material> <type>"; type from `category_types` in `config/seo.json`) and `_yoast_wpseo_title` ("<name> | <brand>", brand from `config/seo.json`, at most 60 characters) are built by code; `_yoast_wpseo_metadesc` is written by the same LLM provider as the intro (120–155 characters, keyphrase exactly once and starting within the first 70, all few-shot examples in `config/seo.json` sent for every product, no emoji or hashtags, same phrase guards plus its own `banned` list there; left out with a warning if still invalid after 3 retries). Only empty fields are filled; other `_yoast_*` keys are never touched. `apply --write` and autofill send them in the same PUT as the texts, after saving the old values to the backup database, and re-fetch to verify. In GitHub Actions that database is discarded with the runner.
- **`_eyla_generated` marker:** every written product gets this meta key, a JSON value with the written values, `generated_at` (UTC) and `fields`: `provider` and `model` per field (description and meta_description: the LLM; short_description: the LLM provider and model, or provider `template-fallback` with the template id such as `any-2` when all 3 tries failed validation; focus_keyphrase and seo_title: provider `code`). Old markers with one top-level `provider` still read: their short description shows as `unknown-legacy`. A product whose marker records its texts is never filled again, even if its text is later emptied. To let autofill redo a product, delete the meta key in WordPress.
- **Secrets:** set `WC_BASE_URL`, `WP_USERNAME`, `WP_APP_PASSWORD`, `GEMINI_API_KEY` and `GROQ_API_KEY` as repository secrets.
- **Locally:** `uv run eyla autofill` is a dry run; add `--write` to write, `--limit N` to cap how many products are written and `--id N` to target one product.
- **Measuring human edits:** `uv run eyla edits` (read-only) compares each marked product's generated texts with the current ones (HTML stripped, entities unescaped, whitespace collapsed) and prints edit % per field plus a summary, overall and per (field, provider). `--show ID` prints a colored word diff (removed red, added green); `--csv [PATH]` writes the rows (default `data/edits.csv`).

## Roadmap (all planned, none implemented yet)
- Real LLM intro writer
- SQLite backup of old values
- Write text fields back to WooCommerce after review
- Measure how much mom edits the drafts, by diff
