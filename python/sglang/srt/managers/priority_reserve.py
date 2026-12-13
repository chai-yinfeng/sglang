"""Pool room kept for the requests of the higher priority class.

--priority-reserve-tokens: a request ranked below --priority-reserve-class is
admitted for prefill only if that many tokens stay free or evictable after it,
so a request of the class above finds room when it arrives.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req


def tokens_needed(req: Req, *, max_new_tokens_cap: int) -> int:
    """Device tokens req's admission takes: input not on the device, and its output."""
    max_new = max(req.sampling_params.max_new_tokens - len(req.output_ids), 0)
    return (
        len(req.full_untruncated_fill_ids)
        - req.prefix_len
        + min(max_new, max_new_tokens_cap)
    )


def ranks_below(*, priority: Optional[int], boundary: int, priority_sign: int) -> bool:
    """priority_sign is -1 when higher values are scheduled first."""
    if priority is None:
        return False
    return (priority - boundary) * priority_sign > 0


class PriorityReserve:
    def __init__(
        self,
        *,
        reserve_tokens: int,
        boundary: Optional[int],
        priority_sign: int,
        max_new_tokens_cap: int,
    ):
        self.enabled = reserve_tokens > 0 and boundary is not None
        self._reserve_tokens = reserve_tokens
        self._boundary = boundary
        self._priority_sign = priority_sign
        self._max_new_tokens_cap = max_new_tokens_cap

    def holds(self, req: Req, *, remaining_tokens: int, engine_idle: bool) -> bool:
        """Whether admitting req now would leave less than the reserve."""
        # Nothing runs and nothing else was admitted: the room is of no use kept.
        if (
            engine_idle
            or not self.enabled
            or not ranks_below(
                priority=req.priority,
                boundary=self._boundary,
                priority_sign=self._priority_sign,
            )
        ):
            return False
        needed = tokens_needed(req, max_new_tokens_cap=self._max_new_tokens_cap)
        return remaining_tokens - needed < self._reserve_tokens
