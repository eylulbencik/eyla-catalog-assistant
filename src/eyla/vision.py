"""Image understanding: colors and alt texts for a product's images, from a multimodal model.

The model only describes what it sees; code decides what is kept. Colors are filtered against
config/colors.json, alt texts are checked against the product's attributes and the usual wording
guards, and anything rejected is asked for again (see VisionService).
"""

import json
import mimetypes
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import httpx
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types
from pydantic import BaseModel, ConfigDict
from rich.console import Console
from rich.table import Table
from rich.text import Text

from eyla import timing
from eyla.gemini_writer import DEFAULT_FALLBACK_MODEL, DEFAULT_MODEL, GeminiError
from eyla.models import Product, ProductImage
from eyla.retry import (
    DEFAULT_TEMPERATURE,
    LLM_TIMEOUT,
    TRANSIENT_STATUS,
    TransientError,
    WriterError,
    read_temperature,
    transient_http_error,
    with_retry,
)
from eyla.seo import clean_metadesc, is_emoji
from eyla.text import ascii_fold, fold, lower_tr, spelling_problems
from eyla.woo_client import WooError

if TYPE_CHECKING:
    from eyla.generator import SuggestionGenerator

COLORS_FIELD = "colors"
ALT_FIELD = "alt_text"
SUMMARY_FIELD = "visual_summary"
VISION_FIELDS = (COLORS_FIELD, ALT_FIELD, SUMMARY_FIELD)  # the names under which the `_eyla_generated` marker records them
IMAGE_TIMEOUT = 60.0  # seconds per image download
_ATTRIBUTES = (
    ("stone_types", "stone types"), ("metal", "metal"), ("pearl_size", "pearl size"), ("stone_size", "stone size"),
)


class VisionError(WriterError):
    """An image could not be downloaded, or the vision model failed."""


class AllVisionWritersFailed(VisionError):
    """Every configured vision model failed (each one after its own retries)."""


@dataclass(frozen=True)
class ImageData:
    """A downloaded image, ready to be sent to the model."""

    id: int
    mime: str
    data: bytes


class VisionWriter(Protocol):
    """Looks at the images of one product and answers with JSON text:
    {"colors": [...], "visual_summary": "...", "alt_texts": [{"image_id": 1, "alt": "..."}]}."""

    name: str
    model: str

    def describe(self, product: Product, images: list[ImageData], prompt: str) -> str: ...


class VisionDraft(BaseModel):
    """What the image model found, after the guards: ready to preview and write."""

    model_config = ConfigDict(frozen=True)

    colors: list[str] = []  # allowed colors only, at most two
    visual_summary: str = ""  # one Turkish sentence about what is visible; "" when none passed the guards
    alt_texts: dict[int, str] = {}  # media id -> alt text, only for images whose alt was empty
    provider: str | None = None
    model: str | None = None
    warnings: list[str] = []
    # Facts from an earlier run (the `_eyla_generated` marker and the color tags): they feed the text
    # prompts but are never written again. `colors` and `visual_summary` are what this run found.
    known_colors: list[str] = []
    known_summary: str = ""

    @property
    def fact_colors(self) -> list[str]:
        """The colors the texts may mention: this run's, else the known ones."""
        return self.colors or self.known_colors

    @property
    def fact_summary(self) -> str:
        """What is visible, for the texts: this run's summary, else the known one."""
        return self.visual_summary or self.known_summary


# --- config and guards -------------------------------------------------------------------------------

class ColorRules:
    """config/colors.json: the allowed colors and the rules for combining them."""

    def __init__(self, path: Path) -> None:
        with path.open(encoding="utf-8") as f:
            self._cfg: dict[str, Any] = json.load(f)
        self.allowed: list[str] = self._cfg["allowed"]
        self.max_colors: int = self._cfg["max_colors"]
        self.finish: str = self._cfg["finish"]
        self.rules: list[str] = self._cfg["rules"]
        self._by_fold = {fold(color): color for color in self.allowed}

    def is_color(self, name: str) -> bool:
        return fold(name) in self._by_fold

    def filter(self, raw: object) -> list[str]:
        """The model's colors reduced to what may be used; [] when nothing valid is left.

        Unknown colors and repeats are dropped. The finish ("metalik") only counts together with a
        base color and then takes exactly one: at most two colors in all, in the order given. A
        finish without a base color is dropped, so the result may be empty.
        """
        if not isinstance(raw, list):
            return []
        colors = list(dict.fromkeys(
            self._by_fold[fold(c)] for c in raw if isinstance(c, str) and fold(c) in self._by_fold
        ))
        bases = [c for c in colors if c != self.finish]
        if self.finish in colors:
            return [] if not bases else [bases[0], self.finish]
        return bases[: self.max_colors]


class AltRules:
    """config/vision.json: the limits and wording rules of an alt text."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.min_chars: int = cfg["min_chars"]
        self.max_chars: int = cfg["max_chars"]
        self.forbidden_starts: list[str] = cfg["forbidden_starts"]
        self.metal_words: list[str] = cfg["metal_words"]
        self.spelling_words: list[str] = cfg["spelling_words"]  # correctly spelled words, checked for ASCII-folded forms
        self.attribute_words: list[str] = cfg["attribute_words"]  # clasp and metal words: they come from attributes
        self.rules: list[str] = cfg["rules"]


def _mentions(folded_text: str, folded_word: str) -> bool:
    """The word, at a word start, with any suffix (Turkish is agglutinative)."""
    return re.search(rf"(?<!\w){re.escape(folded_word)}", folded_text) is not None


def attribute_problems(rules: AltRules, text: str) -> list[str]:
    """Clasp and metal words in an alt text or a summary. Compared ASCII-folded, at a word start with any
    suffix ("kilitli"), so a word written without its Turkish letters does not slip through."""
    plain = ascii_fold(text)
    return [
        f"it must not mention {word} (clasp and metal come from the product attributes)"
        for word in rules.attribute_words
        if re.search(rf"(?<!\w){re.escape(ascii_fold(word))}", plain)
    ]


def alt_problems(checker: "SuggestionGenerator", rules: AltRules, product: Product, alt: str) -> list[str]:
    """Everything wrong with an alt text; [] = valid.

    Length, emoji, a forbidden first word, a stone or metal the product does not have, the banned
    phrases (false craft claims included), and for a non-worn product body-placement words.
    """
    problems: list[str] = []
    text = " ".join(alt.split())
    folded = fold(text)
    if not rules.min_chars <= len(text) <= rules.max_chars:
        problems.append(f"it is {len(text)} characters, it must be {rules.min_chars}-{rules.max_chars}")
    if any(is_emoji(ch) for ch in text):
        problems.append("it must not contain emoji")
    if "#" in text:
        problems.append("it must not contain a hashtag")
    first = re.match(r"\W*(\w+)", folded)
    if first and any(first.group(1).startswith(fold(word)) for word in rules.forbidden_starts):
        problems.append(f"it must not start with {', '.join(rules.forbidden_starts)}")

    owned = [fold(s) for s in product.stone_types]
    pearl = checker.material_class(product) != "stone"
    for term in checker.material_terms():
        if not _mentions(folded, term):
            continue
        if term == "inci":
            consistent = pearl
        else:
            consistent = any(term in s or s in term for s in owned)
        if not consistent:
            problems.append(f"it names {term}, which the product data does not list")
    metals = [fold(m) for m in product.metal]
    for word in rules.metal_words:
        if _mentions(folded, fold(word)) and not any(fold(word) in m or m in fold(word) for m in metals):
            problems.append(f"it names {word}, which the product data does not list")

    problems += spelling_problems(text, rules.spelling_words)
    problems += attribute_problems(rules, text)
    problems += [f"banned phrase: {phrase}" for _, phrase in checker.find_banned(text)]
    problems += [f"forbidden wording: {phrase}" for _, phrase in checker.find_wording_violations(product, text)]
    return list(dict.fromkeys(problems))


def summary_problems(checker: "SuggestionGenerator", product: Product, text: str, rules: AltRules) -> list[str]:
    """Everything wrong with a visual summary; [] = valid. One sentence of what is visible, which
    must pass the same wording guards as any text (banned phrases, name-gated structure words),
    use correct Turkish characters and name neither the clasp nor the metal."""
    if not text:
        return ["no visual summary given"]
    problems: list[str] = []
    if is_emoji(text[-1]) or any(is_emoji(ch) for ch in text):
        problems.append("it must not contain emoji")
    if re.search(r"[.!?…]\s*\S", text):
        problems.append("it must be exactly one sentence")
    problems += spelling_problems(text, rules.spelling_words)
    problems += attribute_problems(rules, text)
    problems += [f"banned phrase: {phrase}" for _, phrase in checker.find_banned(text)]
    problems += [f"forbidden wording: {phrase}" for _, phrase in checker.find_wording_violations(product, text)]
    return list(dict.fromkeys(problems))


# --- the service -------------------------------------------------------------------------------------

def download_image(image: ProductImage, timeout: float = IMAGE_TIMEOUT) -> ImageData:
    """Fetch one image (60 s timeout, retried on network errors and 5xx like the text writers)."""

    def fetch() -> ImageData:
        try:
            response = httpx.get(image.src, timeout=timeout, follow_redirects=True)
            response.raise_for_status()
        except httpx.HTTPStatusError as e:
            if e.response.status_code in TRANSIENT_STATUS:
                raise transient_http_error(e.response.status_code) from None
            raise VisionError(f"HTTP {e.response.status_code} while downloading image {image.id}") from None
        mime = response.headers.get("content-type", "").split(";")[0].strip()
        if not mime.startswith("image/"):
            mime = mimetypes.guess_type(image.src.split("?")[0])[0] or "image/jpeg"
        return ImageData(id=image.id, mime=mime, data=response.content)

    try:
        with timing.label(step="image download", field=f"image {image.id}"):
            return with_retry(fetch)
    except TransientError as e:
        raise VisionError(f"image {image.id}: {e.gave_up()}") from None


class VisionService:
    """Asks the vision models (in order) and applies the guards, regenerating what fails."""

    def __init__(
        self,
        writers: list[tuple[str, VisionWriter]],
        checker: "SuggestionGenerator",
        colors_path: Path,
        vision_path: Path,
        fetch: Callable[[ProductImage], ImageData] = download_image,
    ) -> None:
        self._writers = writers
        self._checker = checker
        self.colors = ColorRules(colors_path)
        with vision_path.open(encoding="utf-8") as f:
            cfg = json.load(f)
        self.alt = AltRules(cfg["alt"])
        self.summary_rules: list[str] = cfg["summary_rules"]
        self.language_rule: str = cfg["language_rule"]
        self._max_tries: int = cfg["max_tries"]
        self._max_images: int = cfg["max_images"]
        self._fetch = fetch

    def needs_colors(self, product: Product) -> bool:
        """False when the product already carries a color tag: colors are added once."""
        return not any(self.colors.is_color(tag) for tag in product.tags)

    @staticmethod
    def empty_alt_ids(product: Product) -> list[int]:
        return [image.id for image in product.images if not image.alt.strip()]

    def needed(self, product: Product) -> tuple[bool, list[int]]:
        """(colors wanted, ids of the images that want an alt text). Nothing wanted without images."""
        if not product.images:
            return False, []
        return self.needs_colors(product), self.empty_alt_ids(product)

    def stored(self, product: Product) -> VisionDraft:
        """The vision facts kept from earlier runs, as a draft with only `known_*` set.

        The summary comes from the `_eyla_generated` marker (and is dropped when it no longer passes the
        guards); the colors from the product's color tags and the marker.
        """
        try:
            marker = json.loads(product.eyla_generated or "{}")
        except ValueError:
            marker = {}
        marker = marker if isinstance(marker, dict) else {}
        summary = marker.get(SUMMARY_FIELD)
        summary = " ".join(summary.split()) if isinstance(summary, str) else ""
        if summary and summary_problems(self._checker, product, summary, self.alt):
            summary = ""
        raw = marker.get(COLORS_FIELD)
        listed = [c.strip() for c in raw.split(",")] if isinstance(raw, str) else []
        colors = self.colors.filter([*(t for t in product.tags if self.colors.is_color(t)), *listed])
        info = marker.get("fields", {}).get(SUMMARY_FIELD) if isinstance(marker.get("fields"), dict) else None
        info = info if isinstance(info, dict) else {}
        return VisionDraft(
            known_colors=colors, known_summary=summary, provider=info.get("provider"), model=info.get("model"),
        )

    def analyze(self, product: Product, *, fresh: bool = False) -> VisionDraft | None:
        """Colors, alt texts and a visual summary for what the product still lacks.

        The model is asked only for what is missing: colors when there is no color tag, alt texts for
        empty alts, the summary when none is stored in the marker (or with `fresh`). What is stored
        comes back as `known_*` facts for the text prompts. None when there is nothing at all.

        Raises VisionError / WriterError when the images or every model fail.
        """
        known = self.stored(product)
        want_colors, alt_ids = self.needed(product)
        want_summary = bool(product.images) and (fresh or not known.known_summary)
        if not want_colors and not alt_ids and not want_summary:
            return known if known.known_colors or known.known_summary else None
        images = [self._fetch(image) for image in product.images[: self._max_images]]
        wanted_alts = [i for i in alt_ids if i in {image.id for image in images}]
        colors: list[str] = []
        summary = ""
        alts: dict[int, str] = {}
        avoid: list[str] = []
        provider = model = None
        for _ in range(self._max_tries):
            prompt = self.build_prompt(
                product, want_colors and not colors, [i for i in wanted_alts if i not in alts], avoid,
                want_summary=want_summary and not summary,
            )
            started = time.perf_counter()
            raw, provider, model = self._ask(product, images, prompt)
            asked = time.perf_counter() - started
            data = self._parse(raw)
            avoid = []
            if want_colors and not colors:
                colors = self.colors.filter(data.get("colors"))
                if not colors:
                    avoid.append(f"colors: none valid; use only {', '.join(self.colors.allowed)}")
            if want_summary and not summary:
                found = " ".join(clean_metadesc(data.get("visual_summary") or "").split()) if isinstance(
                    data.get("visual_summary"), str
                ) else ""
                if problems := summary_problems(self._checker, product, found, self.alt):
                    avoid.append(f"visual summary: {'; '.join(problems)}")
                else:
                    summary = found
            returned = {a["image_id"]: a["alt"] for a in self._alt_entries(data)}
            for image_id in wanted_alts:
                if image_id in alts:
                    continue
                alt = " ".join(clean_metadesc(returned.get(image_id, "")).split())
                if problems := alt_problems(self._checker, self.alt, product, alt) if alt else ["no alt text given"]:
                    avoid.append(f"alt text of image {image_id}: {'; '.join(problems)}")
                else:
                    alts[image_id] = alt
            if avoid:
                timing.rejected("llm vision", "colors, summary, alt texts", provider, model, asked, avoid)
            else:
                break
        warnings = [f"left out after {self._max_tries} tries: {problem}" for problem in avoid]
        return VisionDraft(
            colors=colors, visual_summary=summary, alt_texts=alts, provider=provider, model=model, warnings=warnings,
            known_colors=known.known_colors, known_summary=known.known_summary,
        )

    def _ask(self, product: Product, images: list[ImageData], prompt: str) -> tuple[str, str, str]:
        """(answer, provider, model) of the first model that answers; each has done its own retries."""
        failures: list[str] = []
        for name, writer in self._writers:
            try:
                with timing.watch("llm vision", "colors, summary, alt texts", name, writer.model):
                    return writer.describe(product, images, prompt), name, writer.model
            except WriterError as e:
                failures.append(f"{name}: {e}")
        raise AllVisionWritersFailed("All vision models failed: " + "; ".join(failures))

    @staticmethod
    def _parse(raw: str) -> dict[str, Any]:
        try:
            data = json.loads(raw)
        except (ValueError, TypeError):
            return {}
        return data if isinstance(data, dict) else {}

    @staticmethod
    def _alt_entries(data: dict[str, Any]) -> list[dict[str, Any]]:
        entries = data.get("alt_texts")
        found = []
        for entry in entries if isinstance(entries, list) else []:
            if isinstance(entry, dict) and isinstance(entry.get("image_id"), int) and isinstance(entry.get("alt"), str):
                found.append(entry)
        return found

    def build_prompt(
        self, product: Product, want_colors: bool, alt_ids: list[int], avoid: list[str], want_summary: bool = True
    ) -> str:
        facts = ["Product:", f"- name: {product.name}"]
        facts += [f"- {label}: {', '.join(values)}" for field, label in _ATTRIBUTES if (values := getattr(product, field))]
        facts += [f"- categories: {', '.join(product.categories)}"]
        lines = [
            "You see the product photos of one handmade jewelry piece. Describe them as JSON.",
            "The images are labelled 'Image id N'. Answer with the JSON object only.",
            self.language_rule,
            "",
            "Colors" if want_colors else "Colors: not needed, answer with an empty list.",
        ]
        if want_colors:
            lines += [f"- {rule}" for rule in self.colors.rules]
            lines += [f"- Allowed colors: {', '.join(self.colors.allowed)}"]
        if want_summary:
            lines += ["", "Visual summary"]
            lines += [f"- {rule}" for rule in self.summary_rules]
        lines += ["", "Alt texts: " + (f"write one for each of these image ids: {', '.join(map(str, alt_ids))}" if alt_ids else "not needed, answer with an empty list.")]
        if alt_ids:
            lines += [f"- {rule}" for rule in self.alt.rules]
        if alt_ids or want_summary:
            lines += self._checker.constraint_lines(product, avoid)
        elif avoid:
            lines += ["", f"Your previous attempt was rejected: {'; '.join(avoid)}. Fix this."]
        lines += ["", *facts]
        return "\n".join(lines)


# --- Gemini ------------------------------------------------------------------------------------------

RESPONSE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "colors": {"type": "array", "items": {"type": "string"}},
        "visual_summary": {"type": "string"},
        "alt_texts": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"image_id": {"type": "integer"}, "alt": {"type": "string"}},
                "required": ["image_id", "alt"],
            },
        },
    },
    "required": ["colors", "visual_summary", "alt_texts"],
}


class GeminiVisionWriter:
    """VisionWriter backed by the Gemini API (the same key as the text writers)."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        sleep: Callable[[float], None] = time.sleep,
        temperature: float = DEFAULT_TEMPERATURE,
        timeout: float = LLM_TIMEOUT,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._sleep = sleep
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout * 1000))  # milliseconds
        )

    def __repr__(self) -> str:  # no API key
        return f"GeminiVisionWriter(model={self._model!r})"

    @property
    def model(self) -> str:
        return self._model

    @classmethod
    def from_env(cls) -> "GeminiVisionWriter":
        """GEMINI_API_KEY (required), GEMINI_VISION_MODEL (optional, default: the text model)."""
        return cls._from_env("GEMINI_VISION_MODEL", DEFAULT_MODEL)

    @classmethod
    def lite_from_env(cls) -> "GeminiVisionWriter":
        """The second vision model: GEMINI_FALLBACK_MODEL (optional)."""
        return cls._from_env("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)

    @classmethod
    def _from_env(cls, model_var: str, default: str) -> "GeminiVisionWriter":
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise GeminiError("Missing variable in .env: GEMINI_API_KEY")
        temperature = read_temperature("GEMINI_TEMPERATURE", GeminiError)
        return cls(api_key, os.getenv(model_var) or default, temperature=temperature)

    def describe(self, product: Product, images: list[ImageData], prompt: str) -> str:
        """All images, the name and the attributes go in ONE request; the answer is JSON text."""
        parts: list[Any] = []
        for image in images:
            parts += [f"Image id {image.id}:", types.Part.from_bytes(data=image.data, mime_type=image.mime)]
        parts.append(prompt)
        try:
            return with_retry(lambda: self._call(parts), sleep=self._sleep)
        except TransientError as e:
            raise GeminiError(e.gave_up()) from None

    def _call(self, parts: list[Any]) -> str:
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=parts,
                config=types.GenerateContentConfig(
                    temperature=self._temperature,
                    response_mime_type="application/json",
                    response_json_schema=RESPONSE_SCHEMA,
                ),
            )
        except errors.APIError as e:
            if e.code in TRANSIENT_STATUS:
                raise transient_http_error(e.code) from None
            raise GeminiError(f"Gemini API error (HTTP {e.code})") from None
        text = (response.text or "").strip()
        if not text:
            raise GeminiError("Gemini returned an empty response")
        return text


# --- using a draft -----------------------------------------------------------------------------------

def alt_targets(vision: VisionDraft | None, current: Product) -> dict[int, str]:
    """The alt texts to write: only for images that still have an empty alt in the store right now."""
    if vision is None:
        return {}
    empty = {image.id for image in current.images if not image.alt.strip()}
    return {image_id: alt for image_id, alt in vision.alt_texts.items() if image_id in empty}


def alt_backup_fields(current: Product, targets: dict[int, str]) -> dict[str, str]:
    """Old alt values for the BackupStore, one field per image that is about to be written."""
    return {f"image_alt:{image_id}": next((i.alt for i in current.images if i.id == image_id), "") for image_id in targets}


def new_color_tags(code_tags: list[str], current: Product, colors: list[str]) -> list[str]:
    """The colors that become new tags: not among the code tags and not already on the product."""
    have = {fold(tag) for tag in [*code_tags, *current.tags]}
    return [color for color in colors if fold(color) not in have]


def merged_tags(code_tags: list[str], current: Product, colors: list[str]) -> list[str]:
    """The tag names to write: the code tags (or, when the product has tags, those it has) plus the
    new color tags. Without new colors it is the code tags unchanged (possibly [])."""
    added = new_color_tags(code_tags, current, colors)
    return [*(code_tags or current.tags), *added] if added else code_tags


def write_alts(client: Any, targets: dict[int, str], console: Console) -> dict[int, str]:
    """Write each alt text; one that fails is reported and left out of the result (the rest go on)."""
    written: dict[int, str] = {}
    for image_id, alt in targets.items():
        try:
            client.update_image_alt(image_id, alt)
        except WooError as e:
            console.print(Text(f"Warning: alt text of image {image_id} not written: {e}", style="yellow"))
            continue
        written[image_id] = alt
    return written


def vision_marker_values(colors: list[str], alts: dict[int, str], summary: str = "") -> dict[str, str]:
    """The `_eyla_generated` entries for what was written (a field only when something was written).

    `summary` is the visual summary this run found (not one reused from the marker)."""
    values: dict[str, str] = {}
    if summary:
        values[SUMMARY_FIELD] = summary
    if colors:
        values[COLORS_FIELD] = ", ".join(colors)
    if alts:
        values[ALT_FIELD] = json.dumps({str(k): v for k, v in alts.items()}, ensure_ascii=False)
    return values


def print_vision(console: Console, vision: VisionDraft | None, product: Product | None = None) -> None:
    """Colors and the alt text per image; images whose alt is already set are marked as skipped."""
    if vision is None:
        console.print(Text("Vision: nothing to do (no images, or colors and alt texts are already set)."))
        return
    table = Table(title="Images")
    table.add_column("Image")
    table.add_column("Alt text", ratio=1)
    existing = {image.id: image.alt for image in product.images} if product else {}
    for image_id in dict.fromkeys([*existing, *vision.alt_texts]):
        if existing.get(image_id, "").strip():
            alt = f"skipped: already set ({existing[image_id]})"
        else:
            alt = vision.alt_texts.get(image_id, "(left out)")
        table.add_row(str(image_id), Text(alt))
    console.print(table)
    console.print(Text(f"Colors: {', '.join(vision.colors) or '(none)'}"))
    if vision.visual_summary:
        console.print(Text(f"Visual summary: {vision.visual_summary}"))
    for label, known, found in (
        ("colors", ", ".join(vision.known_colors), bool(vision.colors)),
        ("visual summary", vision.known_summary, bool(vision.visual_summary)),
    ):
        if known and not found:
            console.print(Text(f"Reused from an earlier run ({label}): {known}"))
    for warning in vision.warnings:
        console.print(Text(f"Warning: {warning}", style="yellow"))


def generate_vision(
    vision: "VisionService | None", product: Product, console: Console, *, fresh: bool = False
) -> VisionDraft | None:
    """The vision draft of a product, or None. A failure is a warning: the texts do not depend on it."""
    if vision is None:
        return None
    try:
        return vision.analyze(product, fresh=fresh)
    except WriterError as e:
        console.print(Text(f"Warning: images not analyzed: {e}", style="yellow"))
        return None
