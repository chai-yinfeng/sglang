"""A reload_only request: its cached prefix comes back to the device outside any batch.

--enable-prefix-reload serves the request field. The copy runs on the transfer stream
while decode batches keep running; the prefix is then held for the request's linger_ms.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Callable, Optional

import msgspec

from sglang.srt.managers.schedule_batch import FINISH_LENGTH
from sglang.srt.mem_cache.base_prefix_cache import InitLoadBackParams

if TYPE_CHECKING:
    from sglang.srt.managers.prefix_linger import PrefixLinger
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)

# A reload that finds every transfer slot taken retries this long, then gives up.
# Arbitrary; a host-to-device copy of a 30k-token prefix takes 0.07-0.23 s.
RETRY_S = 0.2

RESIDENT = "resident"
LOADED = "loaded"
MISS = "miss"
NO_ROOM = "no_room"
NO_SLOT = "no_slot"


class PendingReload(msgspec.Struct, frozen=True):
    req: Req
    give_up_at: float  # perf_counter seconds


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


def reload_quota(
    *, free_tokens: int, evictable_tokens: int, reserved_tokens: int
) -> int:
    """Tokens a reload may take without leaving a running request short."""
    return max(free_tokens + evictable_tokens - reserved_tokens, 0)


class PrefixReload:
    """Serves reload_only requests between two batches."""

    def __init__(
        self,
        *,
        enabled: bool,
        tree_cache: Optional[UnifiedRadixCache],
        allocator: Optional[BaseTokenToKVPoolAllocator],
        linger: Optional[PrefixLinger],
        max_new_tokens_cap: int = 0,
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.enabled = enabled
        self._tree_cache = tree_cache
        self._allocator = allocator
        self._linger = linger
        self._max_new_tokens_cap = max_new_tokens_cap
        self._clock = clock
        self._pending: list[PendingReload] = []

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
        elif not cache.has_free_load_back_slot():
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
                # No batch consumes this transfer; consumer_index makes the
                # next prefill batch wait for it.
                cache.ready_to_load_host_cache()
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

    def consumer_index(self, *, own: int) -> int:
        """The transfer a new prefill batch waits for: its own, else one still in flight.

        Transfers share one stream, so waiting for the latest covers the earlier ones.
        """
        if own >= 0 or not self.enabled:
            return own
        latest = self._tree_cache.cache_controller.layer_done_counter.producer_index
        if latest < 0 or self._tree_cache.is_load_back_event_done(latest):
            return own
        return latest

    def forget(self) -> None:
        """Drop the pending requests; the tree they would match is being reset."""
        self._pending = []
