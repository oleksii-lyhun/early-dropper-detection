"""Wall-clock deadlines and flushed progress for every long-running step.

Two rules this enforces, both from operational experience on this repo:

  * nothing runs unbounded — a step that cannot finish inside its budget stops
    and RECORDS that it stopped, rather than hanging. Silence is
    indistinguishable from a deadlock from the outside.
  * every loop prints where it is, flushed, with elapsed and ETA, so a step at
    low CPU can be told apart from a step that is stuck.

`Deadline.expired` is a soft check callers poll between units of work, so a
partial result is always well-formed. `run_with_timeout` is the hard version for
a single opaque call that cannot be decomposed (§2.3's per-fold mining).
"""
from __future__ import annotations

import sys
import time


class Deadline:
    """Soft wall-clock budget, polled between units of work.

    `budget_s=None` means unbounded — allowed only where a step is known to be
    short (index construction), never for search or training loops.
    """

    def __init__(self, budget_s: float | None, label: str = ""):
        self.budget_s = budget_s
        self.label = label
        self.t0 = time.time()
        self.hit = False

    @property
    def elapsed(self) -> float:
        return time.time() - self.t0

    @property
    def remaining(self) -> float:
        return float("inf") if self.budget_s is None else self.budget_s - self.elapsed

    @property
    def expired(self) -> bool:
        if self.budget_s is not None and self.elapsed > self.budget_s:
            self.hit = True
        return self.hit

    def check(self) -> bool:
        """True if the caller should stop now. Announces the first expiry once."""
        was = self.hit
        exp = self.expired
        if exp and not was:
            log(f"{self.label}: DEADLINE {self.budget_s:.0f}s exceeded "
                f"({self.elapsed:.0f}s) — stopping with partial result")
        return exp


class Progress:
    """Per-step progress line with elapsed and ETA."""

    def __init__(self, total: int, label: str, every: int = 1):
        self.total, self.label, self.every = max(1, total), label, every
        self.n = 0
        self.t0 = time.time()
        log(f"{label}: starting, {total} steps")

    def step(self, note: str = "") -> None:
        self.n += 1
        if self.n % self.every and self.n != self.total:
            return
        el = time.time() - self.t0
        eta = el / self.n * (self.total - self.n)
        log(f"{self.label}: {self.n}/{self.total} "
            f"elapsed {el:.0f}s eta {eta:.0f}s{('  ' + note) if note else ''}")

    def done(self) -> float:
        el = time.time() - self.t0
        log(f"{self.label}: done, {self.n}/{self.total} in {el:.0f}s")
        return el


def log(msg: str) -> None:
    """Timestamped, flushed. Unflushed output is why steps look dead."""
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)
    sys.stdout.flush()


def run_with_timeout(fn, timeout_s: float, default=None, label: str = ""):
    """Run `fn()` in a worker process, killing it at `timeout_s`.

    For a single opaque call that cannot poll a Deadline. Returns
    (result, timed_out). On timeout the worker is terminated and `default` is
    returned, so the caller records a partial/absent result instead of hanging.
    """
    import multiprocessing as mp

    def _target(q):
        try:
            q.put(("ok", fn()))
        except Exception as e:  # noqa: BLE001
            q.put(("err", f"{type(e).__name__}: {e}"))

    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_target, args=(q,))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(5)
        if p.is_alive():
            p.kill()
        log(f"{label}: TIMEOUT after {timeout_s:.0f}s — worker killed")
        return default, True
    if q.empty():
        log(f"{label}: worker exited without a result")
        return default, True
    kind, payload = q.get()
    if kind == "err":
        log(f"{label}: worker error {payload}")
        return default, True
    return payload, False
