"""Joint checkpoint pin pressure valve: which pins to degrade so a new hold
fits under --jc-pin-max-ratio, and when a hold is expected to be used
(--jc-pin-overflow expected-use)."""

from __future__ import annotations

from typing import AbstractSet, Callable, List, Optional, Sequence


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
