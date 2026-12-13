"""A finished request's prefix stays on the device until its client's next request.

The request field `linger_ms` asks for it; --prefix-linger-max-ms caps it (0: off).
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Callable, Optional

import msgspec

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache

logger = logging.getLogger(__name__)

# Holds between two log lines.
LOG_EVERY = 200


class LingeringPrefix(msgspec.Struct, frozen=True):
    expires_at: float  # perf_counter seconds
    lock: Any  # TreeLock
    num_tokens: int


def linger_seconds(linger_ms: Optional[int], *, max_s: float) -> float:
    """How long a request asking for `linger_ms` is held; 0 holds nothing."""
    if linger_ms is None or max_s <= 0:
        return 0.0
    return min(linger_ms / 1000, max_s)


def split_expired(
    held: list[LingeringPrefix], *, now: float
) -> tuple[list[LingeringPrefix], list[LingeringPrefix]]:
    """(still held, expired)."""
    kept = [h for h in held if h.expires_at > now]
    expired = [h for h in held if h.expires_at <= now]
    return kept, expired


class PrefixLinger:
    """Keeps the tree locks of finished requests that asked to linger."""

    def __init__(
        self,
        *,
        max_s: float,
        tree_cache: Optional[BasePrefixCache],
        clock: Callable[[], float] = time.perf_counter,
    ):
        self.max_s = max_s
        self._tree_cache = tree_cache
        self._clock = clock
        self._held: list[LingeringPrefix] = []
        self._num_holds = 0
        self._num_tokens = 0

    def arm(self, req: Req, *, linger_ms: Optional[int]) -> None:
        linger_s = linger_seconds(linger_ms, max_s=self.max_s)
        if linger_s > 0:
            req.linger_s = linger_s
            req.finish_linger = self._hold

    def _hold(self, req: Req) -> None:
        # Called by release_kv_cache while the request's own lock is still held.
        req.finish_linger = None
        num_tokens = req.kv.cache_protected_len
        if num_tokens <= 0:
            return
        self.hold_node(node=req.last_node, num_tokens=num_tokens, linger_s=req.linger_s)

    def hold_node(self, *, node: Any, num_tokens: int, linger_s: float) -> None:
        """Lock the device prefix ending at `node` for `linger_s`."""
        lock = self._tree_cache.lock(node)
        if lock is None:
            return
        self._held.append(
            LingeringPrefix(
                expires_at=self._clock() + linger_s,
                lock=lock,
                num_tokens=num_tokens,
            )
        )
        self._num_holds += 1
        self._num_tokens += num_tokens
        if self._num_holds % LOG_EVERY == 0:
            logger.info(
                "prefix_linger: %d prefixes held so far, %d tokens, %d held now",
                self._num_holds,
                self._num_tokens,
                len(self._held),
            )

    def release_expired(self) -> None:
        if not self._held:
            return
        self._held, expired = split_expired(self._held, now=self._clock())
        for h in expired:
            self._tree_cache.unlock(h.lock)

    def forget(self) -> None:
        """Drop the records without unlocking; the tree they point into is being reset."""
        self._held = []
