"""Where a request's cached prefix was when it arrived and when it was admitted.

--trace-prefix-residency logs one `prefix_residency {json}` line per request
admitted for prefill.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Optional

import msgspec
from sglang.srt.mem_cache.common import device_resident_prefix_len

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)


class PrefixResidency(msgspec.Struct):
    """What a waiting request saw on arrival, and the prefill rounds that left it waiting."""

    arrived_at: float  # perf_counter seconds
    arrival_step: int
    device_tokens: int
    free_tokens: int
    evictable_tokens: int
    num_running: int
    num_waiting: int
    chunk_in_progress: bool
    # Reason a round stopped at this request -> number of such rounds.
    passed_over: dict[str, int] = {}


class AdmittedPrefix(msgspec.Struct, frozen=True):
    """The log record of one admitted request; token counts are of its input."""

    rid: str
    priority: Optional[int]
    wait_s: float
    steps: int
    input_tokens: int
    device_on_arrival: int
    device_at_admission: int
    host_hit: int
    host_loaded: int
    free_on_arrival: int
    evictable_on_arrival: int
    running_on_arrival: int
    waiting_on_arrival: int
    chunk_on_arrival: bool
    passed_over: dict[str, int]


def admitted_record(
    req: Req, *, residency: PrefixResidency, now: float, step: int
) -> AdmittedPrefix:
    return AdmittedPrefix(
        rid=str(req.rid),
        priority=req.priority,
        wait_s=round(now - residency.arrived_at, 6),
        steps=step - residency.arrival_step,
        input_tokens=len(req.full_untruncated_fill_ids),
        device_on_arrival=residency.device_tokens,
        # Load-back has already been added to prefix_len at admission.
        device_at_admission=req.prefix_len - req.host_loaded_length,
        host_hit=req.host_hit_length,
        host_loaded=req.host_loaded_length,
        free_on_arrival=residency.free_tokens,
        evictable_on_arrival=residency.evictable_tokens,
        running_on_arrival=residency.num_running,
        waiting_on_arrival=residency.num_waiting,
        chunk_on_arrival=residency.chunk_in_progress,
        passed_over=residency.passed_over,
    )


class PrefixResidencyTrace:
    """Follows each request from the waiting queue to its prefill admission."""

    def __init__(self, *, enabled: bool):
        self.enabled = enabled
        self._step = 0

    def on_step(self) -> None:
        if self.enabled:
            self._step += 1

    def on_arrival(
        self,
        req: Req,
        *,
        tree_cache: BasePrefixCache,
        free_tokens: int,
        num_running: int,
        num_waiting: int,
        chunk_in_progress: bool,
    ) -> None:
        # A request put back in the queue keeps the record of its first arrival.
        if not self.enabled or req.prefix_residency is not None:
            return
        req.prefix_residency = PrefixResidency(
            arrived_at=time.perf_counter(),
            arrival_step=self._step,
            device_tokens=device_resident_prefix_len(req, tree_cache),
            free_tokens=free_tokens,
            evictable_tokens=tree_cache.evictable_size(),
            num_running=num_running,
            num_waiting=num_waiting,
            chunk_in_progress=chunk_in_progress,
        )

    def on_passed_over(self, req: Req, *, reason: str) -> None:
        residency = req.prefix_residency
        if residency is None:
            return
        residency.passed_over[reason] = residency.passed_over.get(reason, 0) + 1

    def on_admitted(self, req: Req) -> None:
        residency = req.prefix_residency
        if residency is None:
            return
        req.prefix_residency = None
        record = admitted_record(
            req, residency=residency, now=time.perf_counter(), step=self._step
        )
        logger.info("prefix_residency %s", msgspec.json.encode(record).decode())
