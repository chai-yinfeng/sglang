"""Joint checkpoint release on a radix tree with a host tier (HiCache).

/unpin_request release=true declares a path dead. Without a host tier its
exclusive tail is evicted (test_joint_checkpoint_sem_pin). With one, eviction
would only demote it: the dead path would keep its host slots until the host LRU
reached it. UnifiedRadixCache.jc_release_exclusive_tail frees it on both tiers.
"""

import unittest

from sglang.srt.mem_cache.base_prefix_cache import EvictParams
from sglang.srt.mem_cache.unified_cache.cache_action import BackupKV
from sglang.srt.mem_cache.unified_cache.components.base import ComponentType
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kits.unified_radix_cache.config import (
    define_config_test_classes,
    requires,
)
from sglang.test.kits.unified_radix_cache.fixtures import (
    build_fixture,
    match_prefix,
    node_children,
    node_device_value,
    node_host_value,
)
from sglang.test.kits.unified_radix_cache.hicache import (
    UnifiedRadixCacheHiCacheFixtures,
)

register_cuda_ci(est_time=6, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=6, suite="stage-b-test-1-gpu-small-amd")

requires_full_only = requires(
    lambda cfg: not cfg.has_swa and not cfg.has_mamba,
    "release needs a FULL-attention-only radix tree",
)


class JointCheckpointReleaseHiCacheSuite(UnifiedRadixCacheHiCacheFixtures):
    def _two_branches(self):
        """prompt -> tail a, prompt -> tail b; everything backed up."""
        cache, allocator, pool = self._build_hicache_fixture(tree_core_backend="python")
        prompt = self._make_seq(1, 2)
        seq_a = prompt + self._make_seq(1000, 2)
        seq_b = prompt + self._make_seq(2000, 1)
        self._insert(cache, allocator, pool, seq_a)
        self._insert(cache, allocator, pool, seq_b)
        self._backup_tree(cache)
        return cache, allocator, prompt, seq_a, seq_b

    def _host_free(self, cache):
        return cache.full_kv_pool_host.available_size()

    @requires_full_only
    def test_release_frees_the_tail_on_both_tiers(self):
        cache, allocator, prompt, seq_a, seq_b = self._two_branches()
        tail = len(seq_a) - len(prompt)
        device_free, host_free = allocator.available_size(), self._host_free(cache)
        node = match_prefix(cache, seq_a).last_device_node

        freed, why = cache.jc_release_exclusive_tail(node)

        self.assertIsNone(why)
        self.assertEqual(freed, tail)
        self.assertEqual(allocator.available_size(), device_free + tail)
        self.assertEqual(self._host_free(cache), host_free + tail)
        m = match_prefix(cache, seq_a)  # only the shared prompt is left
        self.assertEqual(m.device_prefix_len, len(prompt))
        self.assertEqual(m.host_hit_length, 0)
        self.assertEqual(match_prefix(cache, seq_b).device_prefix_len, len(seq_b))
        cache.sanity_check()

    @requires_full_only
    def test_release_of_a_tail_already_on_the_host_only(self):
        cache, allocator, prompt, seq_a, seq_b = self._two_branches()
        tail = len(seq_a) - len(prompt)
        node = match_prefix(cache, seq_a).last_device_node
        # Keep b on the device; a's tail is the only evictable leaf.
        lock_b = cache.inc_lock_ref(match_prefix(cache, seq_b).last_device_node)
        cache.evict(EvictParams(num_tokens=tail))
        self.assertIsNone(node_device_value(cache, node, ComponentType.FULL))
        self.assertIsNotNone(node_host_value(cache, node, ComponentType.FULL))
        device_free, host_free = allocator.available_size(), self._host_free(cache)

        m = match_prefix(cache, seq_a)
        self.assertEqual(m.device_prefix_len, len(prompt))
        anchor = cache.jc_release_anchor(m)
        self.assertEqual(anchor, node)
        freed, why = cache.jc_release_exclusive_tail(anchor)

        self.assertIsNone(why)
        self.assertEqual(freed, tail)
        self.assertEqual(allocator.available_size(), device_free)  # was host-only
        self.assertEqual(self._host_free(cache), host_free + tail)
        self.assertEqual(match_prefix(cache, seq_a).host_hit_length, 0)
        cache.dec_lock_ref(
            match_prefix(cache, seq_b).last_device_node, lock_b.to_dec_params()
        )
        cache.sanity_check()

    @requires_full_only
    def test_release_keeps_what_is_locked_and_goes_up_once_alone(self):
        cache, allocator, prompt, seq_a, seq_b = self._two_branches()
        node_a = match_prefix(cache, seq_a).last_device_node
        node_b = match_prefix(cache, seq_b).last_device_node
        host_free = self._host_free(cache)

        lock = cache.inc_lock_ref(node_a)  # a request still holds a
        freed, why = cache.jc_release_exclusive_tail(node_a)
        self.assertEqual((freed, why), (0, None))
        cache.dec_lock_ref(node_a, lock.to_dec_params())

        freed, _ = cache.jc_release_exclusive_tail(node_b)  # b's own tail only
        self.assertEqual(freed, len(seq_b) - len(prompt))
        self.assertEqual(match_prefix(cache, seq_a).device_prefix_len, len(seq_a))

        # a is the only branch left: the prompt goes with it.
        freed, _ = cache.jc_release_exclusive_tail(node_a)
        self.assertEqual(freed, len(seq_a))
        self.assertEqual(len(node_children(cache, cache.root_node_handle())), 0)
        self.assertEqual(
            self._host_free(cache), host_free + len(seq_a) + len(seq_b) - len(prompt)
        )
        cache.sanity_check()

    @requires_full_only
    def test_release_waits_for_a_backup_in_flight(self):
        """The tail of a request that just finished still has its write-through
        copy in flight; release must settle it and free the tail, not skip it."""
        cache, allocator, pool = self._build_hicache_fixture(tree_core_backend="python")
        seq = self._make_seq(1, 2)
        device_free, host_free = allocator.available_size(), self._host_free(cache)
        self._insert(cache, allocator, pool, seq)
        node = match_prefix(cache, seq).last_device_node
        self.assertGreater(
            cache._execute_and_commit_kv_backup(BackupKV(node_ids=[node])), 0
        )
        self.assertIsNotNone(cache.tree_core.get_write_through_pending_id(node))

        freed, why = cache.jc_release_exclusive_tail(node)

        self.assertEqual((freed, why), (len(seq), None))
        self.assertEqual(allocator.available_size(), device_free)
        self.assertEqual(self._host_free(cache), host_free)
        self.assertEqual(len(node_children(cache, cache.root_node_handle())), 0)
        cache.sanity_check()

    @requires_full_only
    def test_release_frees_a_finished_tail_under_either_write_policy(self):
        """The tail of a request that just finished, as each write policy
        leaves it: write_through has its copy in flight (threshold 1),
        write_through_selective has none (a node's first hit, threshold 2);
        the turns before it are backed up under both. Release frees the whole
        session path past the shared prompt either way."""
        for policy, threshold in (
            ("write_through", 1),
            ("write_through_selective", 2),
        ):
            with self.subTest(policy=policy):
                cache, allocator, pool = build_fixture(
                    self.cfg, tree_core_backend="python"
                )
                self._init_hicache(cache, write_policy=policy)
                cache.write_through_threshold = threshold
                prompt = self._make_seq(1, 2)
                self._insert(cache, allocator, pool, prompt + self._make_seq(9000, 1))
                path = list(prompt)
                for turn in range(3):
                    path += self._make_seq(1000 + 100 * turn, 2)
                    self._insert(cache, allocator, pool, path)
                tail = match_prefix(cache, path).last_device_node
                self.assertEqual(
                    cache.tree_core.is_backuped(tail), policy == "write_through"
                )
                anchor = cache.jc_release_anchor(match_prefix(cache, path))

                freed, why = cache.jc_release_exclusive_tail(anchor)

                self.assertEqual((freed, why), (len(path) - len(prompt), None))
                self.assertEqual(
                    match_prefix(cache, path).device_prefix_len, len(prompt)
                )
                cache.sanity_check()

    @requires_full_only
    def test_release_with_the_rust_tree_core_says_why_it_did_nothing(self):
        """The host-tier walk exists in the Python TreeCore only. On the Rust
        one (the default backend) release with HiCache frees nothing, and
        says so instead of reporting a plain 0."""
        cache, allocator, pool = build_fixture(self.cfg, tree_core_backend="rust")
        self._init_hicache(cache)
        seq = self._make_seq(1, 2)
        self._insert(cache, allocator, pool, seq)
        node = match_prefix(cache, seq).last_device_node
        device_free = allocator.available_size()

        freed, why = cache.jc_release_exclusive_tail(node)

        self.assertEqual(freed, 0)
        self.assertIn("needs the Python TreeCore", why)
        self.assertEqual(allocator.available_size(), device_free)
        self.assertEqual(match_prefix(cache, seq).device_prefix_len, len(seq))

    @requires_full_only
    def test_release_anchor_is_none_when_nothing_is_left(self):
        cache, allocator, prompt, seq_a, seq_b = self._two_branches()
        m = match_prefix(cache, self._make_seq(5000, 1))
        self.assertIsNone(cache.jc_release_anchor(m))


define_config_test_classes(JointCheckpointReleaseHiCacheSuite, globals())


if __name__ == "__main__":
    unittest.main()
