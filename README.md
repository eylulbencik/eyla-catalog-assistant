# Eyla Catalog Assistant

An LLM-powered assistant that writes product content for a small handmade jewelry WooCommerce store in the owner's voice, and does it safely.
I built and maintain the site. Writing product texts by hand was tedious for my mother, who makes every piece, so those fields usually stayed empty.

## Highlights

- Provider chain with fallback: Gemini, then Gemini lite, then Groq, with retry and backoff.
- Guards with regeneration and template fallback: a bad text is regenerated up to 3 times, then replaced by a template or left out.
- Gemini vision with constrained colors: only colors from an allowed list.
- Safe automation: a SQLite backup before every write and a re-fetch check after it.

Python 3.12 · Pydantic · httpx · Gemini (text + vision) · Groq · SQLite · GitHub Actions · pytest

## What it generates

| Field | Written by | Note |
|---|---|---|
| Description | LLM (intro), code (the rest) | Specs, care and shipping lines come from attributes and `config/` |
| Short description | LLM, template fallback | A spec line is added by code |
| Yoast keyphrase, SEO title | code | Title is `<name> \| <brand>`, max 60 chars |
| Yoast meta description | LLM | 120–155 chars, keyphrase once |
| Tags | code | From attributes, plus colors |
| Colors, image alt texts | Gemini vision | Alt text only for images with an empty alt |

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
• …
🚚 Siparişiniz 24 saat içinde kargoda.
```
**Short description**
> Gerçek tatlı su incileriyle sarmal kolye, günlük kombinleri şık şekilde tamamlar 🐚
>
> Tatlı Su İncisi · Paslanmaz Çelik · 40–50 cm

- **Tags (code):** beyaz, inci, kolye, paslanmaz çelik, pembe, tatlı su incisi
- **Colors (vision):** beyaz, pembe
- **Alt text (vision):** Pastella iki sıra tatlı su incisi kolye boyunda sergilenirken beyaz ve pembe tonları görünür.

## Architecture

```mermaid
flowchart LR
    WC[(WooCommerce REST API)] -->|read-only| P[Product model]
    P --> V[Vision: Gemini<br/>colors, alt texts] --> G
    P --> G[Generators<br/>code + LLM]
    G --> GR{Guards}
    GR -->|rejected| G
    GR -->|3 failures| T[Template fallback] --> D[Draft + preview]
    GR -->|ok| D
    D -->|y/N or --write| B[(SQLite backup)]
    B --> W[Write text fields] --> WC
    WC -->|re-fetch| VF[Verify]
```

<details><summary>Module map</summary>

| `src/eyla/` | Role |
|---|---|
| `__init__.py`, `apply.py`, `autofill.py` | CLI, preview/write/verify, unattended autofill |
| `woo_client.py`, `models.py`, `backup.py`, `drafts.py` | WooCommerce client, `Product` model, SQLite backup, saved drafts |
| `generator.py`, `short_description.py`, `seo.py`, `tags.py` | `IntroWriter` Protocol, prompts, guards; short description, Yoast, tags |
| `gemini_writer.py`, `groq_writer.py`, `fallback.py`, `retry.py` | Writers, provider chain, retry with backoff |
| `vision.py`, `vision_fill.py`, `seo_fill.py` | Vision, `eyla vision`, `eyla seo` |
| `edits.py`, `compare.py`, `timing.py`, `text.py` | Edit rate, comparison, timing, Turkish helpers |

</details>

## Design decisions

- Code does what is deterministic (specs, keyphrase, title, tags); the LLM only writes language.
- `IntroWriter` is a Protocol, so providers are swappable; the chain is Gemini, Gemini lite, Groq (`gpt-oss-120b`).
- Guards check banned phrases, false craft claims and structure words; failures are regenerated up to 3 times, then use a template.
- Vision returns JSON; code keeps only allowed colors (max 2).
- Few-shot examples in `config/` instead of fine-tuning, so changing the voice means editing JSON.
- HTML entities in names and terms are unescaped when reading from WooCommerce.

## Safety

- Read-only by default: writing needs `--write`, and `apply`, `seo` and `vision` ask y/N first.
- Only text fields are written: never price, stock, attributes or the name.
- Only empty fields are filled; existing text is never overwritten.
- Old values go to `data/backups.sqlite` before every write.
- After a write the product is fetched again and compared with what was sent.
- Drafts are saved, so `--write` writes what was previewed.

## Automation

A GitHub Actions workflow runs `eyla autofill --limit 5` every 30 minutes and on manual dispatch. It runs the tests first and uses repository secrets. It only touches draft products with empty texts, so the owner publishing a product is the approval.

## Measuring quality

`eyla edits` compares the generated texts with what is in the store now and prints the edit rate per field and provider. Results will be added once the full catalog (~150 products) is processed.

Groq models, compared on 4 products:
| Model | Result |
|---|---|
| `gpt-oss-20b` | returned empty responses |
| `qwen3.8-27b` | repeated the same template across products |
| `gpt-oss-120b` | most natural Turkish, but once invented a chain detail, now blocked by a guard |

I kept `gpt-oss-120b`; its provider and model are recorded per field, so `eyla edits` can compare it with Gemini.

## Limitations

Free-tier API quotas limit how much can be processed per day. The catalog processed so far is small. Guards are lexical (word-based), not semantic. Output quality varies by provider.

## Setup and usage

Needs Python 3.12+ and [uv](https://docs.astral.sh/uv/). Variables are in `.env.example`.
```bash
uv sync
cp .env.example .env   # then fill in the values
uv run pytest -q       # 845 tests, no network needed
```

| Command | What it does |
|---|---|
| `eyla draft <id> [--fresh] [--provider P]` | Generate and save a draft, no write |
| `eyla apply <id> [--write] [--fresh]` | Preview; with `--write`, y/N, backup, write, verify |
| `eyla seo <id> \| --all-missing [--write]` | Fill only empty Yoast fields |
| `eyla vision <id> [--write]` | Colors (as tags) and alt texts only |
| `eyla autofill [--write\|--dry-run] [--limit N] [--id N]` | Fill empty draft products |
| `eyla edits [--show ID] [--csv [PATH]]` | Measure the owner's edits |
| `eyla compare <id> --models m1,m2` | Compare Groq models on one product |

## Future work

An anklet (halhal) size attribute, a Claude `IntroWriter` to show swapping providers, dynamic few-shot selection, and an offline eval set.

Built with Claude Code as a pair programmer; the design decisions, rules and trade-offs above are mine and were tested on the real store.
