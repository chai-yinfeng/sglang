import time
import unittest
from array import array
from unittest.mock import patch

import msgspec

from sglang.srt.managers.io_struct import DeadlineParams
from sglang.srt.managers.prefix_linger import PrefixLinger, linger_seconds
from sglang.srt.managers.prefix_reload import (
    LoadBackDeferral,
    PrefixReload,
    outranked,
    reload_quota,
    shared_tokens,
    tokens_owed,
)
from sglang.srt.managers.prefix_residency import AdmittedPrefix, PrefixResidencyTrace
from sglang.srt.managers.priority_reserve import PriorityReserve
from sglang.srt.managers.request_deadline import (
    arm_deadline,
    holds_for_spare_capacity,
    sweep_deadlines,
)
from sglang.srt.managers.schedule_batch import FINISH_ABORT, Req, ScheduleBatch
from sglang.srt.managers.schedule_policy import (
    CacheAwarePolicy,
    DeferredLoadBack,
    SchedulePolicy,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_req(rid, origin_input_text, origin_input_ids, sampling_params=None, **kwargs):
    if sampling_params is None:
        sampling_params = SamplingParams()
    return Req(
        rid,
        origin_input_text,
        array("q", origin_input_ids),
        sampling_params,
        **kwargs,
    )


class TestSchedulePolicyHRRN(CustomTestCase):
    def test_calc_priority_hrrn(self):
        """HRRN sorts by response ratio (waited_tokens / uncached_tokens).

        With three fresh reqs (waited_tokens = 0 for all), the ratio is 0 / uncached for each,
        and stable sort keeps original order among equal keys -- effectively pure SUF via the
        rid tie-breaker is avoided, so we set a non-zero arrival snapshot on some reqs to exercise
        the aging half of the formula.
        """
        tree_cache = RadixCache.create_simulated()

        # r_short: small uncached, just arrived (waited=0)
        # r_long:  large uncached, just arrived (waited=0)
        # r_aged:  medium uncached, arrived long ago (waited>>0)
        r_short = _make_req("short", "a", [1])
        r_long = _make_req("long", "a" * 10, list(range(10)))
        r_aged = _make_req("aged", "a" * 3, [1, 2, 3])

        # Fresh reqs arrived with the counter still at 0.
        r_short.arrival_processed_tokens = 0
        r_long.arrival_processed_tokens = 0
        r_aged.arrival_processed_tokens = 0

        waiting_queue = [r_long, r_aged, r_short]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=1000 -> waited_tokens is 1000 for every req here.
        # Ratios: short = 1000/1 = 1000; aged = 1000/3 ~= 333; long = 1000/10 = 100.
        # Highest ratio first -> short, aged, long.
        policy.calc_priority(waiting_queue, processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "short")
        self.assertEqual(waiting_queue[1].rid, "aged")
        self.assertEqual(waiting_queue[2].rid, "long")

    def test_calc_priority_hrrn_aging_overtakes_short(self):
        """A long request that has waited enough should overtake a
        just-arrived short request."""
        tree_cache = RadixCache.create_simulated()

        r_long_old = _make_req("long_old", "a" * 100, list(range(100)))
        r_short_new = _make_req("short_new", "a", [1])

        # long_old arrived at counter=0 and has been waiting; short_new
        # just arrived (its snapshot equals the current counter).
        r_long_old.arrival_processed_tokens = 0
        r_short_new.arrival_processed_tokens = 100000

        waiting_queue = [r_short_new, r_long_old]

        policy = SchedulePolicy(
            policy="hrrn",
            tree_cache=tree_cache,
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )
        # processed_tokens=100000 -> long_old.waited = 100000, ratio = 100000/100 = 1000.
        #                            short_new.waited = 0, ratio = 0.
        # long_old should now be first.
        policy.calc_priority(waiting_queue, processed_tokens=100000)

        self.assertEqual(waiting_queue[0].rid, "long_old")
        self.assertEqual(waiting_queue[1].rid, "short_new")

    def test_calc_priority_hrrn_cached_length_affects_order(self):
        """Cached prefix length shortens uncached, so reqs with the same input
        length can sort differently by HRRN. Also verifies rid tie-break for
        equal-ratio reqs.

        Uses _sort_by_hrrn directly to bypass the prefix-match pass inside
        calc_priority, which would overwrite num_matched_prefix_tokens.
        """
        r_more_cached = _make_req("a", "x" * 100, list(range(100)))
        r_less_cached = _make_req("b", "x" * 100, list(range(100)))
        r_tie = _make_req("c", "x" * 100, list(range(100)))

        # r_more_cached: 90 cached -> uncached = 10 -> ratio = 1000 / 10 = 100.
        # r_less_cached:  0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10.
        # r_tie:          0 cached -> uncached = 100 -> ratio = 1000 / 100 = 10 (ties with r_less_cached; rid "b" < "c").
        r_more_cached.num_matched_prefix_tokens = 90
        r_less_cached.num_matched_prefix_tokens = 0
        r_tie.num_matched_prefix_tokens = 0
        r_more_cached.arrival_processed_tokens = 0
        r_less_cached.arrival_processed_tokens = 0
        r_tie.arrival_processed_tokens = 0

        waiting_queue = [r_tie, r_less_cached, r_more_cached]
        SchedulePolicy._sort_by_hrrn(waiting_queue, set(), processed_tokens=1000)

        self.assertEqual(waiting_queue[0].rid, "a")
        self.assertEqual(waiting_queue[1].rid, "b")
        self.assertEqual(waiting_queue[2].rid, "c")


class TestShortestPrefillFirst(CustomTestCase):
    def setUp(self):
        self.policy = SchedulePolicy(
            policy="shortest-prefill-first",
            tree_cache=RadixCache.create_simulated(),
            enable_hierarchical_cache=True,
            enable_priority_scheduling=False,
            schedule_low_priority_values_first=False,
        )

    def make_req(self, rid, uncached, *, cached=0, arrived=0):
        req = _make_req(rid, "", list(range(uncached + cached)))
        req.full_untruncated_fill_ids = req.origin_input_ids[:]
        req.num_matched_prefix_tokens = cached
        req.prefix_len = cached
        req.time_stats.wait_queue_entry_time = arrived
        return req

    def test_calc_priority_uses_uncached_work(self):
        cached = self.make_req("cached", 16, cached=4096)
        short = self.make_req("short", 32)
        long = self.make_req("long", 1024)
        queue = [long, short, cached]
        with patch.object(self.policy, "_compute_prefix_matches", return_value=set()):
            self.policy.calc_priority(queue)
        self.assertEqual([req.rid for req in queue], ["cached", "short", "long"])

    def test_equal_work_uses_arrival_time(self):
        older = self.make_req("z", 32, arrived=1)
        newer = self.make_req("a", 32, arrived=2)
        queue = [newer, older]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [older, newer])

    def test_duplicate_prefix_is_deprioritized(self):
        duplicate = self.make_req("duplicate", 1)
        other = self.make_req("other", 1024)
        queue = [duplicate, other]
        with patch.object(
            self.policy, "_compute_prefix_matches", return_value={duplicate.rid}
        ):
            self.policy.calc_priority(queue)
        self.assertEqual(queue, [other, duplicate])

    def test_retracted_output_is_part_of_uncached_work(self):
        replay = self.make_req("replay", 16, cached=1024)
        replay.output_ids.extend([0] * 64)
        short = self.make_req("short", 32)
        queue = [replay, short]
        self.policy._sort_by_shortest_prefill(queue, set())
        self.assertEqual(queue, [short, replay])

    def test_chunk_limit_reserves_complete_short_prefills(self):
        continuation = self.make_req("continuation", 16384)
        waiting = [self.make_req("a", 512), self.make_req("b", 1024)]
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(continuation, waiting, 4096, 256),
            2560,
        )

    def test_reservation_rounds_to_pages_and_keeps_continuation_progress(self):
        continuation = self.make_req("continuation", 16384)
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 257)], 4096, 256
            ),
            3584,
        )
        self.assertEqual(
            self.policy.shortest_prefill_chunk_limit(
                continuation, [self.make_req("short", 3840)], 4096, 256
            ),
            256,
        )

    def test_no_reservation_when_request_cannot_fit_or_is_not_shorter(self):
        continuation = self.make_req("continuation", 8192)
        for waiting, budget in [
            ([], 4096),
            ([self.make_req("same", 8192)], 4096),
            ([self.make_req("too-large", 4096)], 4096),
            ([self.make_req("short", 1)], 256),
        ]:
            with self.subTest(budget=budget, waiting=[req.rid for req in waiting]):
                self.assertIsNone(
                    self.policy.shortest_prefill_chunk_limit(
                        continuation, waiting, budget, 256
                    )
                )

    def test_other_policy_keeps_normal_chunk_limit(self):
        self.policy.policy = CacheAwarePolicy.HRRN
        self.assertIsNone(
            self.policy.shortest_prefill_chunk_limit(
                self.make_req("continuation", 8192),
                [self.make_req("short", 512)],
                4096,
                256,
            )
        )


class _StubTreeLocks:
    """The two tree calls PrefixLinger makes."""

    def __init__(self):
        self.unlocked = []

    def lock(self, node):
        return ("lock", node)

    def unlock(self, lock):
        self.unlocked.append(lock)


class TestPrefixLinger(CustomTestCase):
    """Request field linger_ms under --prefix-linger-max-ms (prefix_linger.py)."""

    def finished_req(self, linger, *, rid, linger_ms, cached_len=100):
        req = _make_req(rid, "a", [1, 2, 3], priority=0)
        linger.arm(req, linger_ms=linger_ms)
        req.last_node = rid
        req.kv.cache_protected_len = cached_len
        return req

    def test_the_cap_bounds_the_request_and_zero_turns_it_off(self):
        self.assertEqual(linger_seconds(50, max_s=2.0), 0.05)
        self.assertEqual(linger_seconds(5000, max_s=2.0), 2.0)
        self.assertEqual(linger_seconds(50, max_s=0.0), 0.0)
        self.assertEqual(linger_seconds(None, max_s=2.0), 0.0)

    def test_a_finished_prefix_is_unlocked_when_its_time_is_over(self):
        tree, now = _StubTreeLocks(), [10.0]
        linger = PrefixLinger(max_s=2.0, tree_cache=tree, clock=lambda: now[0])
        short = self.finished_req(linger, rid="short", linger_ms=50)
        long = self.finished_req(linger, rid="long", linger_ms=500)
        short.finish_linger(short)
        long.finish_linger(long)
        self.assertIsNone(short.finish_linger)
        now[0] = 10.04
        linger.release_expired()
        self.assertEqual(tree.unlocked, [])
        now[0] = 10.06
        linger.release_expired()
        self.assertEqual(tree.unlocked, [("lock", "short")])
        now[0] = 10.6
        linger.release_expired()
        self.assertEqual(tree.unlocked, [("lock", "short"), ("lock", "long")])

    def test_nothing_is_held_without_the_field_or_without_cached_tokens(self):
        tree = _StubTreeLocks()
        linger = PrefixLinger(max_s=2.0, tree_cache=tree, clock=lambda: 0.0)
        plain = self.finished_req(linger, rid="plain", linger_ms=None)
        self.assertIsNone(plain.finish_linger)
        empty = self.finished_req(linger, rid="empty", linger_ms=50, cached_len=0)
        empty.finish_linger(empty)
        linger._clock = lambda: 100.0
        linger.release_expired()
        self.assertEqual(tree.unlocked, [])
        off = PrefixLinger(max_s=0.0, tree_cache=None)
        ignored = self.finished_req(off, rid="ignored", linger_ms=50)
        self.assertIsNone(ignored.finish_linger)


class _StubCounter:
    num_counters = 3

    def __init__(self):
        self.producer_index = -1


class _StubController:
    def __init__(self):
        self.layer_done_counter = _StubCounter()
        self.ack_load_queue = []


class _StubReloadCache(_StubTreeLocks):
    """The tree calls PrefixReload makes; `host` is what init_load_back loads back."""

    def __init__(self, *, loadable=True):
        super().__init__()
        self.loadable = loadable
        self.quotas = []
        self.transfers_done = False
        self.cache_controller = _StubController()
        # node -> root-to-node path of (node, start, end)
        self.paths = {}

    def path_spans(self, node):
        return self.paths.get(node, [])

    def evictable_size(self):
        return 1000

    def init_load_back(self, params):
        self.quotas.append(params.mem_quota)
        if not self.loadable or params.host_hit_length > params.mem_quota:
            return 0, params.req.last_node
        return params.host_hit_length, params.best_match_node

    def ready_to_load_host_cache(self):
        self.cache_controller.layer_done_counter.producer_index += 1
        return self.cache_controller.layer_done_counter.producer_index

    def is_load_back_event_done(self, index):
        return self.transfers_done


class _StubAllocator:
    def available_size(self):
        return 500


class TestPrefixReload(CustomTestCase):
    """Request field reload_only under --enable-prefix-reload (prefix_reload.py)."""

    def setUp(self):
        self.now = [10.0]
        self.cache = _StubReloadCache()
        self.linger = PrefixLinger(
            max_s=2.0, tree_cache=self.cache, clock=lambda: self.now[0]
        )
        self.reload = self.make_reload(self.cache)
        # The stub cache has no tree to match in; each test sets the match itself.
        patcher = patch.object(Req, "init_next_round_input", lambda req, cache: None)
        patcher.start()
        self.addCleanup(patcher.stop)

    def make_reload(self, cache, *, enabled=True, defers=False, boundary=None):
        return PrefixReload(
            enabled=enabled,
            deferral=LoadBackDeferral(enabled=defers, boundary=boundary),
            tree_cache=cache,
            allocator=_StubAllocator(),
            linger=self.linger,
            max_new_tokens_cap=4096,
            clock=lambda: self.now[0],
        )

    def submit(self, rid, *, device, host, linger_ms=300, reload=None):
        reload = reload or self.reload
        req = _make_req(rid, "a", [1, 2, 3], priority=0)
        self.linger.arm(req, linger_ms=linger_ms)
        reload.arm(req, reload_only=True)
        req.prefix_len, req.host_hit_length = device, host
        req.last_node, req.best_match_node = f"{rid}-device", f"{rid}-host"
        if reload.takes(req):
            reload.submit(req)
        return req

    def run_pending(self, running=()):
        return self.reload.run_pending(running_reqs=list(running), new_token_ratio=0.5)

    def test_a_host_prefix_is_loaded_back_held_and_answered_with_no_tokens(self):
        req = self.submit("r", device=200, host=800)
        self.assertEqual(self.run_pending(), [req])
        self.assertFalse(self.reload.has_pending())
        self.assertEqual(
            self.cache.cache_controller.layer_done_counter.producer_index, 0
        )
        self.assertEqual(req.finished_reason.to_json(), {"type": "length", "length": 0})
        self.assertEqual((req.cached_tokens, len(req.output_ids)), (1000, 0))
        self.assertEqual(req.last_node, "r-host")
        self.now[0] = 10.31
        self.linger.release_expired()
        self.assertEqual(self.cache.unlocked, [("lock", "r-host")])

    def test_a_resident_prefix_is_held_without_a_transfer(self):
        req = self.submit("r", device=1000, host=0)
        self.assertEqual(self.run_pending(), [req])
        self.assertEqual(
            self.cache.cache_controller.layer_done_counter.producer_index, -1
        )
        self.now[0] = 11.0
        self.linger.release_expired()
        self.assertEqual(self.cache.unlocked, [("lock", "r-device")])

    def test_running_requests_keep_the_room_their_output_needs(self):
        running = _make_req("run", "a", [1, 2, 3], SamplingParams(max_new_tokens=2000))
        running.extend_end = 3
        self.assertEqual(
            tokens_owed(running, max_new_tokens_cap=4096, new_token_ratio=0.5), 1000
        )
        self.assertEqual(
            reload_quota(free_tokens=500, evictable_tokens=1000, reserved_tokens=1000),
            500,
        )
        req = self.submit("r", device=0, host=800)
        self.assertEqual(self.run_pending(running=[running]), [req])
        self.assertEqual(self.cache.quotas, [500])
        # Nothing loaded and nothing on the device: nothing to hold.
        self.assertEqual((req.cached_tokens, req.last_node), (0, "r-device"))
        self.now[0] = 100.0
        self.linger.release_expired()
        self.assertEqual(self.cache.unlocked, [])

    def test_with_a_transfer_in_flight_it_retries_then_gives_up(self):
        # Batches load their own prefixes: one copy in flight leaves two events for them.
        self.cache.cache_controller.ack_load_queue = ["copy"]
        req = self.submit("r", device=0, host=800)
        self.assertEqual(self.run_pending(), [])
        self.assertTrue(self.reload.has_pending())
        self.now[0] = 10.6
        self.assertEqual(self.run_pending(), [req])
        self.assertEqual(req.cached_tokens, 0)

    def test_with_deferred_load_backs_every_transfer_event_can_be_used(self):
        self.cache.cache_controller.ack_load_queue = ["copy", "copy"]
        deferring = self.make_reload(self.cache, defers=True)
        req = self.submit("r", device=0, host=800, reload=deferring)
        self.assertEqual(
            deferring.run_pending(running_reqs=[], new_token_ratio=0.5), [req]
        )
        self.assertEqual(req.cached_tokens, 800)

    def test_with_a_class_boundary_batches_keep_their_transfer_events(self):
        """Some load-backs still run inside their batch, so a reload leaves two events free."""
        self.cache.cache_controller.ack_load_queue = ["copy"]
        mixed = self.make_reload(self.cache, defers=True, boundary=100)
        self.submit("r", device=0, host=800, reload=mixed)
        self.assertEqual(mixed.run_pending(running_reqs=[], new_token_ratio=0.5), [])
        self.assertTrue(mixed.has_pending())

    def test_outranked_by_a_request_of_the_same_or_a_higher_priority(self):
        # Higher values are scheduled first.
        self.assertTrue(outranked(priority=0, other_priorities=[100], priority_sign=-1))
        self.assertTrue(
            outranked(priority=100, other_priorities=[0, 100], priority_sign=-1)
        )
        self.assertFalse(
            outranked(priority=100, other_priorities=[0, 0], priority_sign=-1)
        )
        self.assertFalse(outranked(priority=0, other_priorities=[], priority_sign=-1))
        # Lower values are scheduled first.
        self.assertTrue(outranked(priority=5, other_priorities=[1], priority_sign=1))
        self.assertFalse(outranked(priority=1, other_priorities=[5], priority_sign=1))
        # Without a priority on either side the two count as equal.
        self.assertTrue(
            outranked(priority=None, other_priorities=[0], priority_sign=-1)
        )
        self.assertTrue(
            outranked(priority=100, other_priorities=[None], priority_sign=-1)
        )

    def queued_req(self, rid, *, last_node):
        req = _make_req(rid, "a", [1, 2, 3], priority=0)
        req.last_node = last_node
        return req

    def test_a_request_reading_copied_tokens_waits_until_the_copy_lands(self):
        system, history, turn = ("sys", 0, 100), ("hist", 100, 900), ("turn", 900, 950)
        self.cache.paths = {
            "sys": [system],
            "hist": [system, history],
            "turn": [system, history, turn],
            "other": [system, ("other", 100, 500)],
        }
        self.assertEqual(shared_tokens([system, history, turn], [system, history]), 900)
        self.assertEqual(
            shared_tokens(self.cache.paths["other"], [system, history]), 100
        )
        same_session = self.queued_req("a", last_node="turn")
        shares_system_prompt = self.queued_req("b", last_node="other")
        self.assertFalse(self.reload.waits_for_copy(same_session))
        # The session's history comes back from the host tier: tokens 100-900.
        self.reload.start_deferred(
            [DeferredLoadBack(rid="a", node="hist", first_token=100, num_tokens=800)]
        )
        self.assertEqual(
            self.cache.cache_controller.layer_done_counter.producer_index, 0
        )
        self.assertTrue(self.reload.waits_for_copy(same_session))
        self.assertFalse(self.reload.waits_for_copy(shares_system_prompt))
        self.cache.transfers_done = True
        self.assertFalse(self.reload.waits_for_copy(same_session))

    def test_a_reload_only_copy_keeps_its_readers_in_the_queue_too(self):
        self.cache.paths = {"r-host": [("r-host", 0, 1000)]}
        self.submit("r", device=200, host=800)
        self.run_pending()
        reader = self.queued_req("next", last_node="r-host")
        self.assertTrue(self.reload.waits_for_copy(reader))
        self.cache.transfers_done = True
        self.assertFalse(self.reload.waits_for_copy(reader))

    def test_off_or_failed_validation_leaves_the_request_to_the_queue(self):
        off = self.make_reload(self.cache, enabled=False)
        req = self.submit("r", device=0, host=800, reload=off)
        self.assertFalse(off.takes(req))
        self.assertFalse(off.has_pending())
        rejected = _make_req("x", "a", [1, 2, 3], priority=0)
        self.reload.arm(rejected, reload_only=True)
        rejected.to_finish = FINISH_ABORT("too long")
        self.assertFalse(self.reload.takes(rejected))


class TestPriorityReserve(CustomTestCase):
    def make_req(self, rid, *, priority, input_tokens, prefix_len, max_new_tokens):
        req = _make_req(rid, "a", list(range(input_tokens)), priority=priority)
        req.full_untruncated_fill_ids = list(range(input_tokens))
        req.prefix_len = prefix_len
        req.sampling_params.max_new_tokens = max_new_tokens
        return req

    def test_lower_class_leaves_the_reserve_and_the_class_above_uses_it(self):
        reserve = PriorityReserve(
            reserve_tokens=1000, boundary=100, priority_sign=-1, max_new_tokens_cap=4096
        )
        # 500 input tokens off the device and 100 of output: 600 tokens.
        provisional = self.make_req(
            "p", priority=0, input_tokens=800, prefix_len=300, max_new_tokens=100
        )
        committed = self.make_req(
            "c", priority=100, input_tokens=800, prefix_len=300, max_new_tokens=100
        )
        self.assertFalse(
            reserve.holds(provisional, remaining_tokens=1600, engine_idle=False)
        )
        self.assertTrue(
            reserve.holds(provisional, remaining_tokens=1599, engine_idle=False)
        )
        self.assertFalse(
            reserve.holds(provisional, remaining_tokens=1599, engine_idle=True)
        )
        self.assertFalse(
            reserve.holds(committed, remaining_tokens=600, engine_idle=False)
        )

    def test_low_values_first_reverses_the_classes(self):
        reserve = PriorityReserve(
            reserve_tokens=1000, boundary=0, priority_sign=1, max_new_tokens_cap=4096
        )
        behind = self.make_req(
            "b", priority=5, input_tokens=100, prefix_len=0, max_new_tokens=10
        )
        front = self.make_req(
            "f", priority=0, input_tokens=100, prefix_len=0, max_new_tokens=10
        )
        self.assertTrue(reserve.holds(behind, remaining_tokens=500, engine_idle=False))
        self.assertFalse(reserve.holds(front, remaining_tokens=500, engine_idle=False))


class TestPrefixResidency(CustomTestCase):
    """--trace-prefix-residency: one record per request, logged at its admission."""

    def arrive(self, trace, req):
        trace.on_arrival(
            req,
            tree_cache=RadixCache.create_simulated(),
            free_tokens=4096,
            num_running=2,
            num_waiting=1,
            chunk_in_progress=True,
        )

    def test_the_record_splits_the_prefix_into_device_and_loaded_back(self):
        trace = PrefixResidencyTrace(enabled=True)
        req = _make_req("r", "a", [1, 2, 3], priority=100)
        self.arrive(trace, req)
        trace.on_step()
        trace.on_passed_over(req, reason="NO_TOKEN")
        trace.on_step()
        trace.on_passed_over(req, reason="NO_TOKEN")
        # Put back in the queue: the first arrival stays.
        self.arrive(trace, req)
        trace.on_step()
        req.full_untruncated_fill_ids = array("q", range(100))
        req.host_hit_length = 60
        req.host_loaded_length = 60
        req.prefix_len = 90
        with self.assertLogs("sglang.srt.managers.prefix_residency", "INFO") as logs:
            trace.on_admitted(req)
        line = logs.records[0].getMessage()
        self.assertTrue(line.startswith("prefix_residency "))
        record = msgspec.json.decode(line.split(" ", 1)[1], type=AdmittedPrefix)
        self.assertEqual(record.rid, "r")
        self.assertEqual(record.priority, 100)
        self.assertEqual(record.steps, 3)
        self.assertEqual(record.input_tokens, 100)
        self.assertEqual(record.device_at_admission, 30)
        self.assertEqual(record.host_loaded, 60)
        self.assertEqual(record.passed_over, {"NO_TOKEN": 2})
        self.assertEqual(record.running_on_arrival, 2)
        self.assertTrue(record.chunk_on_arrival)
        self.assertIsNone(req.prefix_residency)
        # Admitted again (a later chunk): nothing more is logged.
        with self.assertNoLogs("sglang.srt.managers.prefix_residency", "INFO"):
            trace.on_admitted(req)

    def test_a_disabled_trace_records_nothing(self):
        trace = PrefixResidencyTrace(enabled=False)
        req = _make_req("r", "a", [1, 2, 3], priority=0)
        self.arrive(trace, req)
        trace.on_step()
        trace.on_passed_over(req, reason="NO_TOKEN")
        self.assertIsNone(req.prefix_residency)
        with self.assertNoLogs("sglang.srt.managers.prefix_residency", "INFO"):
            trace.on_admitted(req)


class TestRequestDeadline(CustomTestCase):
    """GenerateReqInput.deadline under priority scheduling (request_deadline.py)."""

    def req(self, rid, priority, arrived, in_s=None, raise_to=None, expire=False):
        r = _make_req(rid, "a", [1], priority=priority)
        r.time_stats.wait_queue_entry_time = arrived
        if in_s is not None:
            deadline = DeadlineParams(in_s=in_s, priority=raise_to, expire=expire)
            arm_deadline(r, deadline, now=arrived)
        return r

    def test_a_deadline_orders_inside_a_priority_and_never_across(self):
        late = self.req("late", 0, arrived=1.0, in_s=20.0)
        early = self.req("early", 0, arrived=2.0, in_s=10.0)
        plain = self.req("plain", 0, arrived=5.0)
        # Due at 4.0: needed before `plain`, which arrived at 5.0.
        overdue = self.req("overdue", 0, arrived=3.0, in_s=1.0)
        high_slack = self.req("high-slack", 100, arrived=6.0, in_s=1000.0)
        high = self.req("high", 100, arrived=7.0)
        queue = [late, early, plain, overdue, high_slack, high]
        SchedulePolicy._sort_by_priority_and_fcfs(queue, -1)
        self.assertEqual(
            [r.rid for r in queue],
            ["high", "high-slack", "overdue", "plain", "early", "late"],
        )

    def test_sweep_expires_only_what_has_not_started(self):
        waiting_expire = self.req("w-expire", 0, arrived=0.0, in_s=1.0, expire=True)
        waiting_raise = self.req("w-raise", 0, arrived=0.0, in_s=1.0, raise_to=100)
        waiting_ahead = self.req("w-ahead", 0, arrived=0.0, in_s=9.0, expire=True)
        waiting_plain = self.req("w-plain", 0, arrived=0.0, in_s=1.0)
        started_expire = self.req("s-expire", 0, arrived=0.0, in_s=1.0, expire=True)
        started_raise = self.req("s-raise", 0, arrived=0.0, in_s=1.0, raise_to=100)
        sweep = sweep_deadlines(
            waiting=[waiting_expire, waiting_raise, waiting_ahead, waiting_plain],
            started=[started_expire, started_raise],
            now=2.0,
        )
        self.assertEqual([r.rid for r in sweep.expired], ["w-expire"])
        self.assertEqual([r.rid for r in sweep.promoted], ["w-raise", "s-raise"])

    def test_spare_slots_hold_only_a_request_with_slack(self):
        slack = self.req("slack", 0, arrived=0.0, in_s=5.0)
        plain = self.req("plain", 0, arrived=0.0)
        held = lambda r, running, slots, now=1.0: holds_for_spare_capacity(
            r, num_running=running, spare_slots=slots, now=now
        )
        self.assertTrue(held(slack, running=2, slots=2))
        self.assertFalse(held(slack, running=1, slots=2))
        self.assertFalse(held(plain, running=9, slots=2))
        # At its deadline it is an ordinary request; 0 slots turns the rule off.
        self.assertFalse(held(slack, running=9, slots=2, now=5.0))
        self.assertFalse(held(slack, running=9, slots=0))

    def test_a_slot_is_spare_only_after_it_stayed_free_for_the_settle_time(self):
        """A slot that a request just left is kept for the client's next request."""
        s = Scheduler.__new__(Scheduler)
        s._has_request_deadlines, s.deadline_spare_slots = True, 1
        s.deadline_spare_settle_s, s.chunked_req = 0.05, None
        slack = self.req("slack", 0, arrived=0.0, in_s=1e9)
        slack.deadline_at = float("inf")
        busy, idle = (
            ScheduleBatch(reqs=[self.req("d", 0, arrived=0.0)]),
            ScheduleBatch(reqs=[]),
        )
        self.assertTrue(s._deadline_holds(slack, busy, []))
        self.assertTrue(s._deadline_holds(slack, idle, []))
        time.sleep(0.06)
        self.assertFalse(s._deadline_holds(slack, idle, []))
        # Without a settle time the freed slot is spare at once.
        s.deadline_spare_settle_s = 0.0
        self.assertTrue(s._deadline_holds(slack, busy, []))
        self.assertFalse(s._deadline_holds(slack, idle, []))

    def test_scheduler_drops_an_expired_request_once_and_raises_once(self):
        """An expired request leaves the waiting queue with one abort; a later
        step must find nothing left to do for either request."""
        s = Scheduler.__new__(Scheduler)
        expire = self.req("expire", 0, arrived=0.0, in_s=0.0, expire=True)
        raised = self.req("raise", 0, arrived=0.0, in_s=0.0, raise_to=100)
        s.waiting_queue = [expire, raised]
        s.chunked_req = None
        s._has_request_deadlines = True
        s.collect_inflight_reqs = lambda: set()
        aborted = []
        s._abort_dequeued_req = lambda req, finished_reason: aborted.append(
            (req.rid, finished_reason["type"])
        )
        s._apply_request_deadlines()
        s._apply_request_deadlines()
        self.assertEqual(aborted, [("expire", "abort")])
        self.assertEqual(s.waiting_queue, [raised])
        self.assertEqual((raised.priority, raised.deadline_priority), (100, None))

    def test_scheduler_counts_every_started_request_against_the_slots(self):
        s = Scheduler.__new__(Scheduler)
        s._has_request_deadlines, s.deadline_spare_slots = True, 2
        slack = self.req("slack", 0, arrived=0.0, in_s=1e9)
        slack.deadline_at = float("inf")
        chunked, decoding, admitted = (self.req(n, 0, arrived=0.0) for n in "cda")
        s.chunked_req = None
        self.assertFalse(s._deadline_holds(slack, ScheduleBatch(reqs=[decoding]), []))
        # One decoding plus one admitted in this round, or plus the chunked prefill.
        self.assertTrue(
            s._deadline_holds(slack, ScheduleBatch(reqs=[decoding]), [admitted])
        )
        s.chunked_req = chunked
        self.assertTrue(s._deadline_holds(slack, ScheduleBatch(reqs=[decoding]), []))
        # The chunked request listed twice is one request.
        self.assertFalse(s._deadline_holds(slack, ScheduleBatch(reqs=[]), [chunked]))


if __name__ == "__main__":
    unittest.main()
