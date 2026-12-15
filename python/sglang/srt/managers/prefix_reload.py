"""Host-to-device copies of cached prefixes that no batch waits for.

--enable-prefix-reload serves the request field reload_only: the prompt's prefix is
loaded back between two batches and held for the request's linger_ms.
--defer-load-back does the same for an ordinary request: the round that starts its
load-back does not admit it (--defer-load-back-class: a request of that class or
above only while a request at least as urgent would wait for the copy). Either way the copy runs on the transfer stream while
other batches run, and a request that reads the copied tokens waits in the queue.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

import msgspec

from sglang.srt.managers.priority_reserve import ranks_below
from sglang.srt.managers.schedule_batch import FINISH_LENGTH
from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams

if TYPE_CHECKING:
    from sglang.srt.managers.prefix_linger import PrefixLinger
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.managers.schedule_policy import DeferredLoadBack
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

# A reload that finds every transfer slot taken retries this long, then gives up.
# Arbitrary; a host-to-device copy of a 30k-token prefix takes 0.07-0.23 s.
RETRY_S = 0.5

RESIDENT = "resident"
LOADED = "loaded"
MISS = "miss"
NO_ROOM = "no_room"
NO_SLOT = "no_slot"


class PendingReload(msgspec.Struct, frozen=True):
    req: Req
    give_up_at: float  # perf_counter seconds


class CopyInFlight(msgspec.Struct, frozen=True):
    node: Any  # deepest tree node of the copied path
    first_token: int  # the copy covers the path's tokens from this offset on
    producer: int  # the transfer's index in the cache controller's layer counter


class ReloadResult(msgspec.Struct, frozen=True):
    """Token counts are of the request's cached prefix."""

    rid: str
    outcome: str
    device_tokens: int  # on the device before the reload
    host_tokens: int  # on the host tier only
    loaded_tokens: int
    held_s: float


def tokens_owed(req: Req, *, max_new_tokens_cap: int, new_token_ratio: float) -> int:
    """Pool tokens a running request may still take: its input not yet computed and its output."""
    ratio = 1.0 if req.sampling_params.ignore_eos else new_token_ratio
    output = min(
        max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
        max_new_tokens_cap,
    )
    # extend_end is None until the request's first prefill round.
    computed = req.extend_end if req.extend_end is not None else req.prefix_len
    pending_input = max(len(req.full_untruncated_fill_ids) - computed, 0)
    return pending_input + int(output * ratio)


def shared_tokens(a: list[tuple[Any, int, int]], b: list[tuple[Any, int, int]]) -> int:
    """Length of the common prefix of two root-to-node paths of (node, start, end)."""
    shared = 0
    for (node_a, _, end_a), (node_b, _, _) in zip(a, b):
        if node_a != node_b:
            break
        shared = end_a
    return shared


def outranked(
    *,
    priority: Optional[int],
    other_priorities: list[Optional[int]],
    priority_sign: int,
) -> bool:
    """Whether one of the others is at least as urgent as priority.

    priority_sign is -1 when higher values are scheduled first. A request
    without a priority counts as equal to any other.
    """
    return any(
        priority is None or other is None or (other - priority) * priority_sign <= 0
        for other in other_priorities
    )


class LoadBackDeferral(msgspec.Struct, frozen=True):
    """Which host-tier load-backs --defer-load-back takes out of their batch."""

    enabled: bool = False
    # --defer-load-back-class; None defers every load-back.
    boundary: Optional[int] = None
    priority_sign: int = -1

    @property
    def events_kept_for_batches(self) -> int:
        # With a class boundary some prefill batches start transfers of their own,
        # two at a time with overlap scheduling; their events must stay free.
        return 0 if self.boundary is None else 2

    def applies(self, req: Req, *, others: list[Req]) -> bool:
        """Whether req's load-back runs out of band, given the requests that would wait for it."""
        if not self.enabled:
            return False
        if self.boundary is None:
            return True
        return ranks_below(
            priority=req.priority,
            boundary=self.boundary,
            priority_sign=self.priority_sign,
        ) or outranked(
            priority=req.priority,
            other_priorities=[r.priority for r in others],
            priority_sign=self.priority_sign,
        )


def reload_quota(
    *, free_tokens: int, evictable_tokens: int, reserved_tokens: int
) -> int:
    """Tokens a reload may take without leaving a running request short."""
    return max(free_tokens + evictable_tokens - reserved_tokens, 0)


class PrefixReload:
    """Starts the copies no batch waits for and keeps their readers in the queue."""

    def __init__(
        self,
        *,
        enabled: bool,
        deferral: LoadBackDeferral = LoadBackDeferral(),
        tree_cache: Optional[UnifiedRadixCache],
        allocator: Optional[BaseTokenToKVPoolAllocator],
        linger: Optional[PrefixLinger],
        max_new_tokens_cap: int = 0,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.enabled = enabled
        self.deferral = deferral
        self._tree_cache = tree_cache
        self._allocator = allocator
        self._linger = linger
        self._max_new_tokens_cap = max_new_tokens_cap
        self._clock = clock
        self._pending: list[PendingReload] = []
        self._in_flight: list[CopyInFlight] = []

    def arm(self, req: Req, *, reload_only: Optional[bool]) -> None:
        req.reload_only = self.enabled and bool(reload_only)

    def takes(self, req: Req) -> bool:
        return req.reload_only and req.to_finish is None

    def submit(self, req: Req) -> None:
        self._pending.append(PendingReload(req=req, give_up_at=self._clock() + RETRY_S))

    def has_pending(self) -> bool:
        return bool(self._pending)

    def run_pending(
        self, *, running_reqs: list[Req], new_token_ratio: float
    ) -> list[Req]:
        """Reload what can be reloaded now; returns the requests to answer."""
        reserved = sum(
            tokens_owed(
                r,
                max_new_tokens_cap=self._max_new_tokens_cap,
                new_token_ratio=new_token_ratio,
            )
            for r in running_reqs
        )
        answered: list[Req] = []
        waiting: list[PendingReload] = []
        for pending in self._pending:
            result = self._reload(pending, reserved_tokens=reserved)
            if result is None:
                waiting.append(pending)
                continue
            logger.info("prefix_reload %s", msgspec.json.encode(result).decode())
            answered.append(pending.req)
        self._pending = waiting
        return answered

    def _reload(
        self, pending: PendingReload, *, reserved_tokens: int
    ) -> Optional[ReloadResult]:
        """None: every transfer slot is taken, try again at the next step."""
        req, cache = pending.req, self._tree_cache
        req.init_next_round_input(cache)
        device_tokens, host_tokens = req.prefix_len, req.host_hit_length
        loaded_tokens = 0
        if host_tokens <= 0:
            outcome = RESIDENT if device_tokens > 0 else MISS
        elif not self._has_transfer_slot():
            if self._clock() < pending.give_up_at:
                return None
            outcome = NO_SLOT
        else:
            loaded = cache.init_load_back(
                InitLoadBackParams(
                    best_match_node=req.best_match_node,
                    host_hit_length=host_tokens,
                    mem_quota=reload_quota(
                        free_tokens=self._allocator.available_size(),
                        evictable_tokens=cache.evictable_size(),
                        reserved_tokens=reserved_tokens,
                    ),
                    req=req,
                )
            )
            if loaded is not None:
                loaded_tokens, req.last_node = loaded
            outcome = LOADED if loaded_tokens > 0 else NO_ROOM
            if loaded_tokens > 0:
                self._start_copies(
                    [(req.last_node, device_tokens)],
                )
        held_tokens = device_tokens + loaded_tokens
        held_s = req.linger_s if held_tokens > 0 else 0.0
        if held_s > 0:
            self._linger.hold_node(
                node=req.last_node, num_tokens=held_tokens, linger_s=held_s
            )
        req.finish_linger = None
        req.cached_tokens = held_tokens
        req.finished_reason = FINISH_LENGTH(length=0)
        return ReloadResult(
            rid=req.rid,
            outcome=outcome,
            device_tokens=device_tokens,
            host_tokens=host_tokens,
            loaded_tokens=loaded_tokens,
            held_s=held_s,
        )

    def _has_transfer_slot(self) -> bool:
        controller = self._tree_cache.cache_controller
        # Without --defer-load-back prefill batches start transfers of their own,
        # two at a time with overlap scheduling; their events must stay free.
        kept_for_batches = (
            self.deferral.events_kept_for_batches if self.deferral.enabled else 2
        )
        return (
            len(controller.ack_load_queue)
            < controller.layer_done_counter.num_counters - kept_for_batches
        )

    def _start_copies(self, paths: list[tuple[Any, int]]) -> None:
        """Start the queued load-backs of (deepest node, first copied token) now."""
        producer = self._tree_cache.ready_to_load_host_cache()
        self._in_flight = self._in_flight + [
            CopyInFlight(node=node, first_token=first_token, producer=producer)
            for node, first_token in paths
        ]

    def start_deferred(self, deferred: list[DeferredLoadBack]) -> None:
        """Start the load-backs an admission pass queued without admitting their requests."""
        if not deferred:
            return
        self._start_copies([(d.node, d.first_token) for d in deferred])
        for d in deferred:
            logger.info(
                "deferred_load_back %s",
                msgspec.json.encode(
                    {
                        "rid": d.rid,
                        "device_tokens": d.first_token,
                        "loaded_tokens": d.num_tokens,
                    }
                ).decode(),
            )

    def waits_for_copy(self, req: Req) -> bool:
        """Whether req's matched prefix has tokens of a copy that has not landed."""
        if not self._in_flight:
            return False
        cache = self._tree_cache
        self._in_flight = [
            c for c in self._in_flight if not cache.is_load_back_event_done(c.producer)
        ]
        if not self._in_flight:
            return False
        path = cache.path_spans(req.last_node)
        return any(
            shared_tokens(path, cache.path_spans(c.node)) > c.first_token
            for c in self._in_flight
        )

    def forget(self) -> None:
        """Drop the pending requests; the tree they would match is being reset."""
        self._pending = []
        self._in_flight = []
