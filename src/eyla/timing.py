"""Timing diagnostics: one stderr line per external call (with --verbose) and an end-of-run summary.

Pure observation: nothing here changes what a call does. Code that makes a call labels it with
`watch(...)` (or `call(...)` for a single request), `with_retry` reports every attempt and every
backoff sleep under the current label, and the guards report rejections. A call without a label
is not recorded.
"""

import re
import sys
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from rich.console import Console
from rich.table import Table

MAX_REASON = 160  # characters of a guard rejection reason shown on a line


@dataclass(frozen=True)
class Label:
    """What a call is for: the step ("llm intro", "woo GET"), the field it serves and who runs it."""

    step: str = ""
    field: str = ""
    provider: str = ""
    model: str = ""


@dataclass(frozen=True)
class Record:
    label: Label
    seconds: float
    outcome: str
    attempt: int | None = None  # None for lines that are not a request attempt
    kind: str = "call"  # "call", "backoff" (a sleep between attempts) or "guard" (a rejected text)


@dataclass
class _Timer:
    verbose: bool = False
    records: list[Record] = field(default_factory=list)


_timer = _Timer()
_label: ContextVar[Label] = ContextVar("eyla_timing_label", default=Label())


def configure(*, verbose: bool = False) -> None:
    """Start a fresh run: forget earlier records and set whether per-call lines are printed."""
    _timer.verbose = verbose
    _timer.records = []


def current() -> Label:
    return _label.get()


@contextmanager
def label(**changes: str) -> Iterator[Label]:
    """Label every call made inside the block; unnamed parts keep the enclosing label's value."""
    new = Label(**{**current().__dict__, **changes})
    token = _label.set(new)
    try:
        yield new
    finally:
        _label.reset(token)


class Watch:
    """The label of a block plus its stopwatch, so a guard can report the call it rejects."""

    def __init__(self, new: Label) -> None:
        self.label = new
        self.seconds = 0.0

    def rejected(self, reasons: list[str]) -> None:
        """The text that came out of the block failed a guard (its calls are already recorded)."""
        _add(Record(self.label, self.seconds, _rejection(reasons), kind="guard"))


@contextmanager
def watch(step: str, field: str = "", provider: str = "", model: str = "") -> Iterator[Watch]:
    with label(step=step, field=field, provider=provider, model=model) as new:
        w = Watch(new)
        started = time.perf_counter()
        try:
            yield w
        finally:
            w.seconds = time.perf_counter() - started


@contextmanager
def call(step: str, field: str = "") -> Iterator[None]:
    """One request that is not retried (attempt 1): ok, or failed with the error's message."""
    with label(step=step, field=field):
        started = time.perf_counter()
        try:
            yield
        except BaseException as e:
            status = getattr(getattr(e, "response", None), "status_code", None)  # an httpx error names its URL
            attempt(1, time.perf_counter() - started, f"failed: HTTP {status}" if status else f"failed: {type(e).__name__}")
            raise
        attempt(1, time.perf_counter() - started, "ok")


def _rejection(reasons: list[str]) -> str:
    return "guard rejected: " + _short("; ".join(reasons))


def rejected(step: str, field: str, provider: str, model: str, seconds: float, reasons: list[str]) -> None:
    """A guard rejected the text of a call made outside `watch` (seconds: how long that call took)."""
    _add(Record(Label(step, field, provider, model), seconds, _rejection(reasons), kind="guard"))


def attempt(number: int, seconds: float, outcome: str) -> None:
    """One request attempt under the current label."""
    if current().step:
        _add(Record(current(), seconds, outcome, attempt=number))


def backoff(after_attempt: int, seconds: float) -> None:
    """A sleep between two attempts (the requested duration)."""
    if current().step:
        _add(Record(current(), seconds, f"slept after attempt {after_attempt}", kind="backoff"))


def retry_outcome(error: Exception, *, final: bool) -> str:
    """"retry 503" for an error that will be retried; "gave up: ..." when it was the last attempt."""
    text = str(error)
    if final:
        return f"gave up: {text}"
    status = re.search(r"HTTP (\d+)", text)
    return f"retry {status.group(1) if status else text}"


def _short(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= MAX_REASON else text[: MAX_REASON - 1] + "…"


def _add(record: Record) -> None:
    _timer.records.append(record)
    if _timer.verbose:
        l = record.label
        who = "/".join(part for part in (l.provider, l.model) if part) or "-"
        if record.kind == "backoff":
            tail = f"sleep {record.seconds:.2f}s | {record.outcome}"
        else:
            number = f"attempt {record.attempt}" if record.attempt else "attempt -"
            tail = f"{number} | {record.seconds:.2f}s | {record.outcome}"
        print(f"[timing] {l.step} | {l.field or '-'} | {who} | {tail}", file=sys.stderr, flush=True)


def summary_rows() -> list[tuple[str, int, int, int, float]]:
    """(step, attempts, retries, guard rejections, seconds) per step, in order of first use.

    Backoff sleeps are their own row. A guard line repeats the time of a call that is already
    counted, so it adds a rejection and no seconds.
    """
    rows: dict[str, list[float]] = {}
    for r in _timer.records:
        step = "backoff" if r.kind == "backoff" else r.label.step
        row = rows.setdefault(step, [0, 0, 0, 0.0])
        if r.kind == "call":
            row[0] += 1
            row[1] += r.outcome.startswith("retry")
            row[3] += r.seconds
        elif r.kind == "guard":
            row[2] += 1
        else:
            row[3] += r.seconds
    return [(step, int(a), int(b), int(c), s) for step, (a, b, c, s) in rows.items()]


def print_summary(console: Console | None = None) -> None:
    """The summary table on stderr; nothing when no call was recorded."""
    rows = summary_rows()
    if not rows:
        return
    table = Table(title="Timing")
    for column in ("Step", "Attempts", "Retries", "Guard rejected", "Total (s)"):
        table.add_column(column, justify="left" if column == "Step" else "right")
    for step, attempts, retries, rejected, seconds in rows:
        table.add_row(step, str(attempts) if step != "backoff" else "-", str(retries), str(rejected), f"{seconds:.2f}")
    (console or Console(stderr=True)).print(table)
