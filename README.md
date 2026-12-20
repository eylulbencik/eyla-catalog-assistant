# Eyla Catalog Assistant

An LLM-powered assistant that writes product content for a small handmade jewelry WooCommerce store in the owner's voice, and does it safely: it only fills empty text fields, backs up everything before a write, and verifies the result.
I built and maintain the site; writing product texts by hand was tedious for my mother, who makes every piece, so those fields usually stayed empty.

## Highlights

- **Provider chain with fallback:** Gemini → Gemini lite → Groq, with retry and exponential backoff.
- **Guards with regeneration and template fallback:** every text is checked, regenerated up to 3 times, then replaced by a template or left out.
- **Gemini vision with constrained colors:** colors come only from an allowed list; alt texts are checked against the product's attributes.
- **Safe automation:** a SQLite backup before every write and re-fetch verification after it.

Python 3.12 · Pydantic · httpx · Gemini (text + vision) · Groq · SQLite · GitHub Actions · pytest

## What it generates

| Field | Written by | Notes |
|---|---|---|
| Description | LLM (intro) + code (the rest) | Intro is 2 paragraphs; stone meaning, specs, care, styling tip, packaging and shipping lines come from `config/` and the product's attributes |
| Short description | LLM, template fallback | One sentence + a spec line (materials · metal · sizes) built by code |
| Yoast focus keyphrase, SEO title | code | `<main material> <type>` and `<name> \| <brand>` (max 60 chars) |
| Yoast meta description | LLM | 120–155 chars, keyphrase exactly once |
| Tags | code | From attributes, plus colors from vision |
| Colors, image alt texts | Gemini vision | Colors limited to `config/colors.json`; alt text only for images whose alt is empty |

### Example (draft for product #52540, Turkish)

**Pastella Sarmal Tatlı Su İncisi Kolye**

**Intro (LLM)**

> Beyaz ve pembe tonlarındaki iki sıra gerçek tatlı su incisi tanelerini elde dizerek hazırladık.
>
> Doğanın bir armağanı olan incilerin form ve tonlarındaki küçük farklılıklar, bu tasarımı tamamen size özel kılar. ✨

**Specs (code)**

```text
Materyal: Tatlı Su İncisi
Metal: Paslanmaz Çelik
İnci boyutu: 7-8 mm
Kilit: Istakoz kilit
Kolye boyu: 40 cm, 45 cm, 50 cm
Uzatma zinciri: Var (5 cm)
```

**Fixed lines (config)**

```text
Bakım
• Parfüm, saç spreyi ve makyaj ürünleriyle temas ettirmeyin.
• Sabun ve deterjanla yıkamayın.
• Ultrasonik veya buharlı temizleyicide temizlemeyin.
• Yüksek sıcaklıktan uzak tutun.
• Diğer takılarla aynı yerde saklamayın.

Takınız kombininizin son dokunuşu, günün sonunda
ilk çıkardığınız parça olsun 🌙

Takınız, el emeğine yakışır bir özenle paketlenip
size ulaştırılır 🤍

🚚 Siparişiniz 24 saat içinde kargoda.
```

**Short description**

```text
Gerçek tatlı su incileriyle sarmal kolye, günlük
kombinleri şık şekilde tamamlar 🐚
Tatlı Su İncisi · Paslanmaz Çelik · 40–50 cm
```

**Tags (code):** beyaz, inci, kolye, paslanmaz çelik, pembe, tatlı su incisi

**Colors (vision):** beyaz, pembe

**Alt text (vision):** Pastella iki sıra tatlı su incisi kolye boyunda sergilenirken beyaz ve pembe tonları görünür.

## Architecture

```mermaid
flowchart LR
    WC[(WooCommerce REST API)] -->|read-only| P[Product model]
    P --> V[Vision: Gemini<br/>colors, alt texts]
    P --> G[Generators<br/>code + LLM intro / short / meta]
    V --> G
    G --> GR{Guards}
    GR -->|rejected| G
    GR -->|3 failures| T[Template fallback]
    GR -->|ok| D[Draft + preview]
    T --> D
    D -->|y/N or --write| B[(SQLite backup)]
    B --> W[Write text fields]
    W --> WC
    WC -->|re-fetch| VF[Verify]
```

<details><summary>Module map</summary>

| Module (`src/eyla/`) | Role |
|---|---|
| `__init__.py` | CLI entry point and all subcommands |
| `woo_client.py` | WooCommerce / WordPress REST client (reads, restricted PUTs, tags, media alt text) |
| `models.py` | Frozen Pydantic `Product` parsed from the API |
| `generator.py` | `SuggestionGenerator`, `IntroWriter` Protocol, prompts, guards, regeneration |
| `gemini_writer.py`, `groq_writer.py` | `IntroWriter` implementations |
| `fallback.py` | Provider chain Gemini → Gemini lite → Groq |
| `retry.py` | Retry with exponential backoff, error classification |
| `short_description.py` | Short description rules, validation and template fallback |
| `seo.py`, `seo_fill.py` | Yoast fields: code-built parts, meta description checks, `eyla seo` |
| `tags.py` | Tags built from attributes |
| `vision.py`, `vision_fill.py` | Gemini vision for colors and alt texts, `eyla vision` |
| `apply.py` | Preview, y/N, backup, write, re-fetch verification |
| `autofill.py` | Unattended run over eligible draft products |
| `backup.py` | Append-only SQLite history of old values |
| `drafts.py` | Saved drafts so `--write` writes what was previewed |
| `edits.py` | Edit-rate analysis of the owner's changes |
| `compare.py` | Side-by-side model comparison |
| `timing.py` | Per-call timing diagnostics |
| `text.py` | Turkish-aware case folding and helpers |

</details>

## Design decisions

- **Code vs LLM.** Anything deterministic (specs, care, keyphrase, title, tags, fixed lines) is built by code; the LLM only writes language: the intro, the short sentence, the meta description.
- **`IntroWriter` Protocol.** The generator depends on the Protocol, not a vendor. `FakeIntroWriter` makes tests run offline.
- **Provider chain with retry.** Gemini → Gemini lite (free-tier quotas are per model) → Groq `openai/gpt-oss-120b`. Server errors, network errors and timeouts are retried 3 times with exponential backoff; HTTP 429 once. One provider writes a draft end to end; `--provider` forces one without fallback.
- **Guards with graceful degradation.** Every generated text is checked, regenerated up to 3 times, and then falls back to a template (short description) or is left out with a warning (meta description). Guards cover:
  - banned phrases in `config/banned_phrases.json` (clichés, misleading, health claims, false craft facts such as claiming to have designed or shaped the stones), matched with Turkish-aware folding;
  - structure words (`katmanlı`, `çift sıra`, `zincir`, …) allowed only if the product name contains them;
  - design features named in the product name must appear in the text;
  - at most one craft word (`el emeği`, `tek tek`, `özenle`) per intro;
  - correct Turkish characters (ASCII-folded spellings of known words are rejected in alt texts);
  - vision output must not name the clasp or metal, which come from attributes, not from the photo.
- **Constrained colors, structured output.** The vision model returns JSON (`response_mime_type="application/json"`); code keeps only colors from the allowed list (max 2, `metalik` only with one base color).
- **Few-shot instead of fine-tuning.** Examples in `config/examples.json` and `config/seo.json` are filtered per product (material class, banned phrases) and put in the prompt. Changing the voice means editing JSON.
- **HTML entities normalized at the read boundary.** WooCommerce returns `&amp;`-style entities in names and terms; they are unescaped when reading so guards and comparisons see real text.

## Safety

- **Read-only by default.** Every command that can write is a dry run until `--write` is given.
- **Preview, then y/N.** `apply`, `seo` and `vision` show the result and ask before writing. Autofill is the one unattended path (see below).
- **Only text fields.** Writes go to description, short description, tags, Yoast meta and image alt text. Price, stock, attributes and the product name are never sent.
- **Fill-only-empty.** Existing text is never overwritten; other `_yoast_*` keys are never touched.
- **Backup before every write.** Old values go to `data/backups.sqlite` (append-only). `eyla backup <id>` creates one manually.
- **Re-fetch verification.** After a write the product is fetched again and compared with what was sent.
- **Saved drafts.** `eyla draft <id>` / `apply <id>` save the draft to `data/drafts/`; `apply <id> --write` writes that draft while the product's name, categories, attributes and modification date are unchanged. `--fresh` forces a new one.
- **Provenance marker.** Each written product gets an `_eyla_generated` meta key recording provider and model per field. A product with that marker is never filled again.

## Automation

`.github/workflows/autofill.yml` runs `eyla autofill --limit 5` every 30 minutes and on manual dispatch (a manual run is a dry run unless the `write` box is ticked). It runs `uv run pytest -q` first and stops if tests fail; credentials are repository secrets; runs never overlap and time out after 10 minutes.

Autofill only touches products with status `draft` whose description and short description are both empty, and skips products with missing required attributes or banned phrases in the output. Publishing is the approval step: nothing is visible to customers until the owner reads the draft and publishes it, and published products are never changed.

## Measuring quality

`uv run eyla edits` compares each marked product's generated texts with what is in the store now (HTML stripped, entities unescaped, whitespace collapsed) and prints the edit rate per field, overall and per (field, provider). `--show ID` prints a colored word diff; `--csv [PATH]` writes the rows (default `data/edits.csv`).

Results will be added once the full catalog (~150 products) is processed.

### Provider choice

Chain: Gemini main → Gemini lite → Groq `gpt-oss-120b`. The Groq model was compared on 4 products (52540, 52573, 52588, 52526):

| Model | Result |
|---|---|
| `gpt-oss-20b` | returned empty responses |
| `qwen3.8-27b` | repeated the same template across products |
| `gpt-oss-120b` | most natural Turkish, but once invented a chain detail, now blocked by a guard |

Since `gpt-oss-120b` passed, `autofill --write` publishes its text like Gemini's. Provider and model are recorded per field in `_eyla_generated`, so `eyla edits` can compare them, and `apply` still warns when a fallback provider wrote a draft.

## Limitations

- Free-tier API quotas limit how many products can be processed per day.
- The catalog processed so far is small.
- Guards are lexical (word-based), not semantic: a sentence that avoids every banned word can still be wrong.
- Output quality varies by provider.

## Setup and usage

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env   # then fill in the values
uv run pytest -q       # 845 tests, no network needed
```

| Variable | Purpose |
|---|---|
| `WC_BASE_URL`, `WP_USERNAME`, `WP_APP_PASSWORD` | WooCommerce / WordPress access (application password) |
| `GEMINI_API_KEY` | Gemini text and vision (without it, the vision step is skipped) |
| `GEMINI_MODEL`, `GEMINI_FALLBACK_MODEL`, `GEMINI_VISION_MODEL` | Model overrides (vision defaults to the text model) |
| `GROQ_API_KEY`, `GROQ_MODEL` | Groq fallback provider |
| `GEMINI_TEMPERATURE`, `GROQ_TEMPERATURE` | Optional sampling temperature |

| Command | What it does |
|---|---|
| `uv run eyla` | List products, show a sample draft (with the fake writer) and attribute warnings |
| `eyla draft <id> [--fresh] [--provider P]` | Generate and save a draft, no write |
| `eyla apply <id> [--write] [--fresh] [--provider P]` | Preview the draft; with `--write`, y/N then backup, write, verify |
| `eyla seo <id> \| --all-missing [--limit N] [--write]` | Fill only empty Yoast fields |
| `eyla vision <id> [--write]` | Colors (as tags) and image alt texts only |
| `eyla autofill [--write\|--dry-run] [--limit N] [--id N]` | Unattended fill of empty draft products |
| `eyla edits [--show ID] [--csv [PATH]]` | Measure how much the owner edited generated texts |
| `eyla compare <id> --models m1,m2` | Compare Groq models side by side on one product (read-only) |
| `eyla backup <id>` | Save a product's current text fields to the local backup database |

`--verbose` on `draft`, `apply` and `vision` prints a timing line per external call.

## Future work

- Anklet (halhal) size attribute.
- A Claude `IntroWriter`, to demonstrate swapping providers behind the Protocol.
- Dynamic few-shot selection (today examples are filtered by material class, not by similarity).
- An offline eval set, so a prompt or model change can be scored without touching the store.
