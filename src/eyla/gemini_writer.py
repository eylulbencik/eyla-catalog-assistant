import os
import time
from collections.abc import Callable

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from eyla.models import Product
from eyla.retry import (
    DEFAULT_TEMPERATURE,
    RETRIES,
    TRANSIENT_STATUS,
    TransientError,
    WriterError,
    read_temperature,
    with_retry,
)

DEFAULT_MODEL = "gemini-3.8-flash"


class GeminiError(WriterError):
    """A clear, readable error raised while using the Gemini API."""


class GeminiIntroWriter:
    """IntroWriter backed by the Gemini API. Only sends the prompt; never touches the store."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        sleep: Callable[[float], None] = time.sleep,
        temperature: float = DEFAULT_TEMPERATURE,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._sleep = sleep
        self._client = genai.Client(api_key=api_key)

    def __repr__(self) -> str:  # no API key
        return f"GeminiIntroWriter(model={self._model!r})"

    @property
    def model(self) -> str:
        return self._model

    @classmethod
    def from_env(cls) -> "GeminiIntroWriter":
        """Read GEMINI_API_KEY (required), GEMINI_MODEL and GEMINI_TEMPERATURE (optional)."""
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise GeminiError("Missing variable in .env: GEMINI_API_KEY")
        temperature = read_temperature("GEMINI_TEMPERATURE", GeminiError)
        return cls(api_key, os.getenv("GEMINI_MODEL") or DEFAULT_MODEL, temperature=temperature)

    def write_intro(self, product: Product, prompt: str) -> str:
        """Send the prompt to Gemini and return the stripped intro text."""
        return self._complete(prompt)

    def write_short(self, product: Product, prompt: str) -> str:
        """Send the short-description prompt to Gemini and return the stripped sentence."""
        return self._complete(prompt)

    def _complete(self, prompt: str) -> str:
        try:
            return with_retry(lambda: self._call(prompt), sleep=self._sleep)
        except TransientError as e:
            raise GeminiError(f"{e} (gave up after {RETRIES} retries)") from None

    def _call(self, prompt: str) -> str:
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=self._temperature),
            )
        except errors.APIError as e:
            if e.code in TRANSIENT_STATUS:
                raise TransientError(f"HTTP {e.code}") from None
            raise GeminiError(f"Gemini API error (HTTP {e.code})") from None
        text = (response.text or "").strip()
        if not text:
            raise GeminiError("Gemini returned an empty response")
        return text
