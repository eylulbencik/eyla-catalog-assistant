import os
import time
from collections.abc import Callable

import groq
from dotenv import load_dotenv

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

# Production model on GroqCloud (self-serve limits), strong multilingual output.
DEFAULT_MODEL = "openai/gpt-oss-120b"


class GroqError(WriterError):
    """A clear, readable error raised while using the Groq API."""


class GroqIntroWriter:
    """IntroWriter backed by the Groq API. Only sends the prompt; never touches the store."""

    name = "groq"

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
        # max_retries=0: the SDK would silently retry on its own; we apply our own policy instead.
        self._client = groq.Groq(api_key=api_key, max_retries=0)

    def __repr__(self) -> str:  # no API key
        return f"GroqIntroWriter(model={self._model!r})"

    @property
    def model(self) -> str:
        return self._model

    @classmethod
    def from_env(cls, model: str | None = None) -> "GroqIntroWriter":
        """Read GROQ_API_KEY (required), GROQ_MODEL and GROQ_TEMPERATURE (optional).

        An explicit `model` wins over GROQ_MODEL (used by `eyla compare`).
        """
        load_dotenv()
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise GroqError("Missing variable in .env: GROQ_API_KEY")
        temperature = read_temperature("GROQ_TEMPERATURE", GroqError)
        return cls(api_key, model or os.getenv("GROQ_MODEL") or DEFAULT_MODEL, temperature=temperature)

    def write_intro(self, product: Product, prompt: str) -> str:
        return self._complete(prompt)

    def write_short(self, product: Product, prompt: str) -> str:
        return self._complete(prompt)

    def _complete(self, prompt: str) -> str:
        try:
            return with_retry(lambda: self._call(prompt), sleep=self._sleep)
        except TransientError as e:
            raise GroqError(f"{e} (gave up after {RETRIES} retries)") from None

    def _call(self, prompt: str) -> str:
        try:
            response = self._client.chat.completions.create(
                model=self._model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self._temperature,
            )
        except groq.APITimeoutError:
            raise TransientError("network error") from None
        except groq.APIStatusError as e:
            if e.status_code in TRANSIENT_STATUS:
                raise TransientError(f"HTTP {e.status_code}") from None
            raise GroqError(f"Groq API error (HTTP {e.status_code})") from None
        except groq.APIConnectionError:
            raise TransientError("network error") from None
        text = (response.choices[0].message.content or "").strip()
        if not text:
            raise GroqError("Groq returned an empty response")
        return text
