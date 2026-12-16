import os
import time
from collections.abc import Callable

from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

from eyla.models import Product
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

DEFAULT_MODEL = "gemini-3.8-flash"
# Free-tier quotas are per model, so this one still answers when the main model returns 429.
DEFAULT_FALLBACK_MODEL = "gemini-3.5-flash-lite"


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
        timeout: float = LLM_TIMEOUT,
    ) -> None:
        self._model = model
        self._temperature = temperature
        self._sleep = sleep
        self._client = genai.Client(
            api_key=api_key, http_options=types.HttpOptions(timeout=int(timeout * 1000))  # milliseconds
        )

    def __repr__(self) -> str:  # no API key
        return f"GeminiIntroWriter(model={self._model!r})"

    @property
    def model(self) -> str:
        return self._model

    @classmethod
    def from_env(cls) -> "GeminiIntroWriter":
        """Read GEMINI_API_KEY (required), GEMINI_MODEL and GEMINI_TEMPERATURE (optional)."""
        return cls._from_env("GEMINI_MODEL", DEFAULT_MODEL)

    @classmethod
    def lite_from_env(cls) -> "GeminiIntroWriter":
        """The second Gemini writer: GEMINI_FALLBACK_MODEL (optional), otherwise like from_env."""
        return cls._from_env("GEMINI_FALLBACK_MODEL", DEFAULT_FALLBACK_MODEL)

    @classmethod
    def _from_env(cls, model_var: str, default: str) -> "GeminiIntroWriter":
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise GeminiError("Missing variable in .env: GEMINI_API_KEY")
        temperature = read_temperature("GEMINI_TEMPERATURE", GeminiError)
        return cls(api_key, os.getenv(model_var) or default, temperature=temperature)

    def write_intro(self, product: Product, prompt: str) -> str:
        """Send the prompt to Gemini and return the stripped intro text."""
        return self._complete(prompt)

    def _complete(self, prompt: str) -> str:
        try:
            return with_retry(lambda: self._call(prompt), sleep=self._sleep)
        except TransientError as e:
            raise GeminiError(e.gave_up()) from None

    def _call(self, prompt: str) -> str:
        try:
            response = self._client.models.generate_content(
                model=self._model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=self._temperature),
            )
        except errors.APIError as e:
            if e.code in TRANSIENT_STATUS:
                raise transient_http_error(e.code) from None
            raise GeminiError(f"Gemini API error (HTTP {e.code})") from None
        text = (response.text or "").strip()
        if not text:
            raise GeminiError("Gemini returned an empty response")
        return text
