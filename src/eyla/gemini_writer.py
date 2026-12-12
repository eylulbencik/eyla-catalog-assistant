import os

from dotenv import load_dotenv
from google import genai
from google.genai import errors

from eyla.models import Product

DEFAULT_MODEL = "gemini-3.8-flash"


class GeminiError(Exception):
    """A clear, readable error raised while using the Gemini API."""


class GeminiIntroWriter:
    """IntroWriter backed by the Gemini API. Only sends the prompt; never touches the store."""

    def __init__(self, api_key: str, model: str = DEFAULT_MODEL) -> None:
        self._model = model
        self._client = genai.Client(api_key=api_key)

    def __repr__(self) -> str:  # no API key
        return f"GeminiIntroWriter(model={self._model!r})"

    @classmethod
    def from_env(cls) -> "GeminiIntroWriter":
        """Read GEMINI_API_KEY (required) and GEMINI_MODEL (optional) from the environment/.env."""
        load_dotenv()
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise GeminiError("Missing variable in .env: GEMINI_API_KEY")
        return cls(api_key, os.getenv("GEMINI_MODEL") or DEFAULT_MODEL)

    def write_intro(self, product: Product, prompt: str) -> str:
        """Send the prompt to Gemini and return the stripped intro text."""
        return self._complete(prompt)

    def write_short(self, product: Product, prompt: str) -> str:
        """Send the short-description prompt to Gemini and return the stripped sentence."""
        return self._complete(prompt)

    def _complete(self, prompt: str) -> str:
        try:
            response = self._client.models.generate_content(model=self._model, contents=prompt)
        except errors.APIError as e:
            raise GeminiError(f"Gemini API error (HTTP {e.code})") from None
        text = (response.text or "").strip()
        if not text:
            raise GeminiError("Gemini returned an empty response")
        return text
