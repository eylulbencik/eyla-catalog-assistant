import os
import socket
import time
from collections.abc import Callable
from typing import TypeVar

import httpcore
import httpx

from eyla import timing

try:  # google-genai talks through httpx2, a separate library whose errors are not httpx's
    import httpx2
except ImportError:  # pragma: no cover
    httpx2 = None

T = TypeVar("T")

DEFAULT_TEMPERATURE = 0.4
RETRIES = 3
RATE_LIMIT_RETRIES = 1  # HTTP 429 is a quota error: retrying the same model rarely helps
BASE_DELAY = 1.0  # seconds; doubles each retry: 1, 2, 4
LLM_TIMEOUT = 60.0  # seconds per LLM request; a timed out request is retried like any transient error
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


TIMEOUT_ERRORS: tuple[type[BaseException], ...] = (
    httpx.TimeoutException,
    httpcore.TimeoutException,
    *((httpx2.TimeoutException,) if httpx2 else ()),
    TimeoutError,
)
TIMED_OUT = "network error: request timed out"


class WriterError(Exception):
    """Base class for readable errors raised by an LLM provider (or by all of them)."""


class TransientError(Exception):
    """A provider call failed in a way that is worth retrying (rate limit, server error, timeout)."""

    retries = 0  # how many retries were made before giving up; set by with_retry

    def gave_up(self) -> str:
        return f"{self} (gave up after {self.retries} {'retry' if self.retries == 1 else 'retries'})"


class RateLimited(TransientError):
    """HTTP 429. Retried at most RATE_LIMIT_RETRIES times, then the next provider takes over."""


def transient_http_error(status: int) -> TransientError:
    """The error for a status in TRANSIENT_STATUS."""
    return (RateLimited if status == 429 else TransientError)(f"HTTP {status}")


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

    Makes up to 1 + retries calls, but stops at the second RateLimited one. Network errors count as transient and become
    TransientError("network error"). Any other exception propagates immediately; once the retries
    are used up, the last TransientError propagates.
    """
    rate_limits = 0
    for attempt in range(retries + 1):
        started = time.perf_counter()
        try:
            try:
                result = fn()
                timing.attempt(attempt + 1, time.perf_counter() - started, "ok")
                return result
            except TIMEOUT_ERRORS:
                raise TransientError(TIMED_OUT) from None
            except NETWORK_ERRORS:
                raise TransientError("network error") from None
        except TransientError as e:
            rate_limits += isinstance(e, RateLimited)
            final = attempt == retries or rate_limits > RATE_LIMIT_RETRIES
            timing.attempt(attempt + 1, time.perf_counter() - started, timing.retry_outcome(e, final=final))
            if final:
                e.retries = attempt
                raise
            timing.backoff(attempt + 1, base_delay * 2**attempt)
            sleep(base_delay * 2**attempt)
        except Exception as e:  # not retried: the caller gets it as it is
            timing.attempt(attempt + 1, time.perf_counter() - started, f"failed: {e}")
            raise
    raise AssertionError("unreachable")
