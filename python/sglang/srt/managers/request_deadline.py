"""Request deadlines under priority scheduling (GenerateReqInput.deadline).

A request may say its result is not needed before a point in time. Until then it
has slack: it is ordered after the requests of its priority that are needed now,
earliest deadline first, and --deadline-spare-slots admits it for prefill only
on spare capacity. At the deadline it becomes an ordinary request, optionally
with a new priority, or is dropped if it asked for that and has not started.

Capacity is spare once fewer than the given number of requests have been running
for --deadline-spare-settle-ms: a client that sends the steps of one task one
after another leaves each slot empty for a few milliseconds between two steps,
and a prefill admitted into that gap delays the step that follows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Iterable, List

import msgspec

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import DeadlineParams
    from sglang.srt.managers.schedule_batch import Req


class DeadlineSweep(msgspec.Struct, frozen=True):
    # Waiting requests whose deadline passed with deadline_expire set.
    expired: List["Req"] = []
    # Requests that take their deadline_priority now.
    promoted: List["Req"] = []


def arm_deadline(req: "Req", deadline: "DeadlineParams", *, now: float) -> None:
    req.deadline_at = now + deadline.in_s
    req.deadline_priority = deadline.priority
    req.deadline_expire = deadline.expire


def needed_at(req: "Req") -> float:
    """When the request's result is first needed, on the time.perf_counter clock."""
    if req.deadline_at is not None:
        return req.deadline_at
    return req.time_stats.wait_queue_entry_time


def has_slack(req: "Req", *, now: float) -> bool:
    return req.deadline_at is not None and now < req.deadline_at


def sort_by_priority_and_need(
    waiting_queue: List["Req"], *, priority_sign: int
) -> None:
    """Priority first; inside a priority, the request needed earliest first.

    A request without a deadline is needed since it arrived, so this is
    arrival order among such requests, and they precede every request of
    their priority whose deadline is still ahead.
    """
    waiting_queue.sort(key=lambda r: (r.priority * priority_sign, needed_at(r)))


def sweep_deadlines(
    *, waiting: Iterable["Req"], started: Iterable["Req"], now: float
) -> DeadlineSweep:
    """The requests whose deadline passed since the last sweep.

    Expiry is for requests that have not started: one that holds KV or has
    produced tokens runs on, and whoever sent it cuts it.
    """
    expired, promoted = [], []
    for req in waiting:
        if req.deadline_at is None or now < req.deadline_at:
            continue
        if req.deadline_expire:
            expired.append(req)
        elif req.deadline_priority is not None:
            promoted.append(req)
    for req in started:
        if (
            req.deadline_at is not None
            and now >= req.deadline_at
            and req.deadline_priority is not None
        ):
            promoted.append(req)
    return DeadlineSweep(expired=expired, promoted=promoted)


def slots_taken_at(
    taken_at: float, *, num_running: int, spare_slots: int, now: float
) -> float:
    """The last time all spare slots were seen taken, updated with this reading."""
    return now if num_running >= spare_slots else taken_at


def holds_for_spare_capacity(
    req: "Req",
    *,
    num_running: int,
    spare_slots: int,
    now: float,
    taken_at: float = float("-inf"),
    settle_s: float = 0.0,
) -> bool:
    """--deadline-spare-slots: a request with slack starts only once fewer than
    spare_slots requests have been running for settle_s (0 slots: rule off)."""
    if spare_slots <= 0 or not has_slack(req, now=now):
        return False
    return num_running >= spare_slots or now - taken_at < settle_s
