import os
import socket
import time
from collections.abc import Callable
from typing import TypeVar

import httpcore
import httpx

try:  # google-genai talks through httpx2, a separate library whose errors are not httpx's
    import httpx2
except ImportError:  # pragma: no cover
    httpx2 = None

T = TypeVar("T")

DEFAULT_TEMPERATURE = 0.4
RETRIES = 3
BASE_DELAY = 1.0  # seconds; doubles each retry: 1, 2, 4
TRANSIENT_STATUS = frozenset({429, 500, 502, 503, 504})


# Connection failures, DNS failures and timeouts, whichever HTTP library raised them.
NETWORK_ERRORS: tuple[type[BaseException], ...] = (
    httpx.TransportError,
    httpcore.NetworkError,
    httpcore.TimeoutException,
    *((httpx2.TransportError,) if httpx2 else ()),
    ConnectionError,
    TimeoutError,
    socket.gaierror,
)


class WriterError(Exception):
    """Base class for readable errors raised by an LLM provider (or by all of them)."""


class TransientError(Exception):
    """A provider call failed in a way that is worth retrying (rate limit, server error, timeout)."""


def read_temperature(var: str, error: type[WriterError]) -> float:
    """Sampling temperature from the environment variable `var`, default 0.4; must be 0 to 2."""
    raw = os.getenv(var)
    if not raw:
        return DEFAULT_TEMPERATURE
    try:
        value = float(raw)
    except ValueError:
        value = -1.0
    if not 0 <= value <= 2:
        raise error(f"{var} must be a number between 0 and 2, got {raw!r}")
    return value


def with_retry(
    fn: Callable[[], T],
    *,
    retries: int = RETRIES,
    base_delay: float = BASE_DELAY,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call fn, retrying only on TransientError with exponential backoff.

    Makes up to 1 + retries calls. Network errors count as transient and become
    TransientError("network error"). Any other exception propagates immediately; once the retries
    are used up, the last TransientError propagates.
    """
    for attempt in range(retries + 1):
        try:
            try:
                return fn()
            except NETWORK_ERRORS:
                raise TransientError("network error") from None
        except TransientError:
            if attempt == retries:
                raise
            sleep(base_delay * 2**attempt)
    raise AssertionError("unreachable")
