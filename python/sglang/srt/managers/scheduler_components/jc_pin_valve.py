"""Joint checkpoint pin pressure valve: which pins to degrade so a new hold
fits under --jc-pin-max-ratio, and when a hold is expected to be used
(--jc-pin-overflow expected-use), and how fast the pool turns over
(--jc-pin-budget turnover)."""

from __future__ import annotations

from collections import deque
from typing import AbstractSet, Callable, Deque, List, Optional, Sequence, Tuple


def select_pins_to_degrade(
    *,
    candidates: Sequence[str],
    fits: Callable[[AbstractSet[str]], bool],
) -> Optional[List[str]]:
    """The pins to degrade, a subset of ``candidates`` (least recently touched
    first), so that ``fits(degraded)`` holds; None when even degrading all of
    them would not make room (then nothing is degraded).

    ``fits`` judges distinct tree tokens, so degrading a pin whose path the
    kept pins or the new hold share frees nothing: candidates are taken in
    order until the new hold fits, then any taken one that is not needed for
    the fit is spared, most recently touched first.
    """
    if not fits(frozenset(candidates)):
        return None
    picked: List[str] = []
    for rid in candidates:
        if fits(frozenset(picked)):
            break
        picked.append(rid)
    for rid in reversed(list(picked)):
        rest = frozenset(r for r in picked if r != rid)
        if fits(rest):
            picked.remove(rid)
    return picked


def aged_expected_use_at(
    *, now: float, pinned_at: float, expected_use_at: Optional[float]
) -> float:
    """When a hold counts as used next under --jc-pin-overflow expected-use
    (time.monotonic()). A hold without a hint is expected at once, from when
    it was taken or renewed. One whose expected use has passed is aged: it
    counts as far ahead as it is overdue, so a hint that did not come true
    gives way to holds still expected."""
    due = pinned_at if expected_use_at is None else expected_use_at
    return due if due >= now else now + (now - due)


class TurnoverRate:
    """Tokens per second the device pool evicted over the last ``window_s``
    seconds: the rate at which arriving requests replace idle KV."""

    def __init__(self, *, window_s: float, min_gap_s: float):
        self._window_s = window_s
        self._min_gap_s = min_gap_s
        # (time.monotonic(), evicted tokens since start), oldest first.
        self._samples: Deque[Tuple[float, int]] = deque()

    def observe(self, *, now: float, evicted_total: int) -> None:
        if self._samples and now - self._samples[-1][0] < self._min_gap_s:
            return
        self._samples.append((now, evicted_total))
        # Keep one sample at or before the window's start.
        while len(self._samples) > 2 and self._samples[1][0] <= now - self._window_s:
            self._samples.popleft()

    def rate(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        (t0, n0), (t1, n1) = self._samples[0], self._samples[-1]
        return (n1 - n0) / (t1 - t0) if t1 > t0 else 0.0


def select_pins_beyond_turnover(
    *,
    nearest_first: Sequence[str],
    wait_s: Callable[[str], float],
    held_tokens: Callable[[AbstractSet[str]], int],
    idle_tokens: int,
    rate: float,
) -> List[str]:
    """The pins the pool cannot keep until their expected use
    (--jc-pin-budget turnover). Pins are taken nearest expected use first;
    one stays when the tokens held with it (``held_tokens(excluded)``) fit in
    ``idle_tokens`` less what the pool evicts while it waits
    (``rate`` x ``wait_s``)."""
    dropped: List[str] = []
    later = list(nearest_first)
    for rid in nearest_first:
        later.remove(rid)
        limit = idle_tokens - rate * wait_s(rid)
        if held_tokens(frozenset(later) | frozenset(dropped)) > limit:
            dropped.append(rid)
    return dropped
