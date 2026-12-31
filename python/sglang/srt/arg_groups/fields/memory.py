"""Config fields of the ``memory`` namespace."""

from __future__ import annotations

import json
from typing import (
    Any,
    Dict,
    Optional,
)

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    A,
    Arg,
)
from sglang.srt.arg_groups.choices import RADIX_EVICTION_POLICY_CHOICES


class Memory(msgspec.Struct):
    """Namespace ``memory``."""

    _NS_PATH = "memory"
    radix_eviction_policy: A[
        str,
        Arg(
            help=(
                "The eviction policy of radix trees. 'lru' stands for Least "
                "Recently Used, 'lfu' stands for Least Frequently Used, 'slru' "
                "stands for Segmented Least Recently Used, 'priority' evicts "
                "lower-priority requests first, and 'tlru' stands for "
                "Tail-Optimized LRU (arXiv:2510.15152), which evicts the part of "
                "a conversation that cannot affect tail TTFT before falling back "
                "to LRU. See "
                "https://docs.sglang.io/docs/advanced_features/radix_eviction_policy "
                "for what each policy optimizes for."
            ),
            choices=RADIX_EVICTION_POLICY_CHOICES,
            resolvable=True,
        ),
    ] = "lru"
    # The value alone cannot distinguish the default from an explicit LRU
    # choice, which model-specific defaults must preserve.
    _radix_eviction_policy_explicitly_set: A[bool, Arg(no_cli=True)] = False
    radix_eviction_policy_config: A[
        Optional[Dict[str, Any]],
        Arg(
            help=(
                "Tuning parameters for --radix-eviction-policy, as a json object "
                "passed to the policy as keyword arguments. 'slru' takes "
                "protected_threshold (int, default 2), e.g. "
                "'{\"protected_threshold\": 4}'; 'tlru' takes threshold and "
                "next_prompt_estimate (ints, tokens), e.g. "
                '\'{"threshold": 4096, "next_prompt_estimate": 512}\'. An '
                "unrecognized key fails at startup, naming the key and the "
                "policy. See "
                "https://docs.sglang.io/docs/advanced_features/radix_eviction_policy#policy-parameters "
                "for the full parameter list."
            ),
            type_parser=json.loads,
        ),
    ] = None
    disable_radix_cache: A[
        bool,
        Arg(
            help="Disable RadixAttention for prefix caching.",
            resolvable=True,
        ),
    ] = False
    enable_page_major_kv_layout: A[
        bool,
        "Store the Mamba state and full/SWA KV caches as one entry per token "
        "slot, holding every layer's state, in a single page-granular buffer "
        "instead of one buffer per layer. Implied by --enable-unified-memory, "
        "and currently supported only with it.",
    ] = False
    enable_unified_memory: A[
        bool,
        "Replace the statically-partitioned hybrid-model pools (full-attn KV + "
        "SWA/Mamba state) with one byte buffer split dynamically between "
        "sub-pools. Requires stride-aware attention, linear-attention and Mamba "
        "backends; the allowed backends and the supported PD-disaggregation and "
        "speculative-decoding configurations are validated at startup.",
    ] = False
    enable_session_radix_cache: A[
        bool,
        "Track per-session references on UnifiedRadixCache KV: eviction consumes unreferenced entries before referenced ones, and closing a session only dereferences its KV.",
    ] = False
    radix_cache_backend: A[
        Optional[str],
        "Name of a radix-cache backend previously registered via register_radix_cache_backend. Omit this flag to use the built-in default cache selection chain.",
    ] = None
    enable_joint_checkpoint: A[
        bool,
        Arg(
            help="Enable the engine-side KV operations on the radix cache, which a client that manages KV itself calls (formerly --enable-joint-checkpoint, still accepted; a joint checkpoint is kept by the client and does not need this switch): /pin_request and /unpin_request hold a running request's KV prefix in the tree independent of the request's lifetime, /abort_request accepts discard=true to release a request's KV without inserting it into the tree, and a /generate carrying truncate={rid, pos} cuts request rid at absolute position pos, keeping its KV prefix in the tree, and continues from there ahead of the waiting queue; a /generate carrying jc_pin_on_finish={} (or {\"ttl_s\": s}) takes that hold itself when the request finishes into the tree.",
            cli_name="--enable-kv-operations",
            aliases=["--enable-joint-checkpoint"],
        ),
    ] = False
    jc_pause_timeout_s: A[
        float,
        "Joint checkpoint: a request paused by /pause_request or by its lookahead budget for longer than this many seconds is aborted (finish_reason abort, pause timeout). Only used with --enable-kv-operations.",
    ] = 300.0
    jc_pin_ttl_s: A[
        float,
        "Joint checkpoint: a /pin_request hold is released this many seconds after it was taken (or last renewed by pinning the same rid again), unless the request sets its own ttl_s. Must be in (0, --jc-pin-max-ttl-s]. Only used with --enable-kv-operations.",
    ] = 600.0
    jc_pin_max_ttl_s: A[
        float,
        "Joint checkpoint: the longest TTL a pin may have; a /pin_request or jc_pin_on_finish ttl_s above it, or <= 0, is refused. Only used with --enable-kv-operations.",
    ] = 3600.0
    jc_pin_max_ratio: A[
        float,
        "Joint checkpoint: /pin_request is refused when the distinct tree tokens held by pins (a prefix shared by several holds counted once) would exceed this fraction of the KV pool. <= 0 disables the cap. Only used with --enable-kv-operations.",
    ] = 0.5
    jc_pin_overflow: A[
        str,
        Arg(
            help=(
                "Joint checkpoint: what a new pin does when --jc-pin-max-ratio "
                "would be exceeded. 'lru' degrades other pins, least recently "
                "pinned or renewed first, until it fits (a degraded pin loses "
                "its lock; its KV stays in the tree, evictable), and refuses "
                "only if it cannot fit even then; 'next-use' degrades the pins "
                "expected to be used latest first (a pin's /pin_request "
                "resume_in_s hint, else its expiry), and only pins expected "
                "later than the new hold, which otherwise gets a partial hold "
                "or is refused; 'expected-use' is next-use with two changes: "
                "a pin without a resume_in_s hint is expected at once (from "
                "when it was taken or renewed) instead of at its expiry, and "
                "a pin whose expected use has passed counts as far ahead as "
                "it is overdue; 'refuse' refuses the new pin. The same order "
                "decides which pins give way when a request needs their KV. "
                "Only used with --enable-kv-operations."
            ),
            choices=["lru", "next-use", "expected-use", "refuse"],
        ),
    ] = "lru"
    jc_pin_budget: A[
        str,
        Arg(
            help=(
                "Joint checkpoint: what --jc-pin-max-ratio counts. 'distinct': "
                "the distinct tree tokens the holds keep; 'exclusive': only those "
                "of them no in-flight request (running, chunked or paused) holds "
                "itself, i.e. the tokens kept resident by pins alone. Under "
                "'exclusive' the cap is also re-checked whenever the set of "
                "in-flight requests changes, degrading pins until it fits. "
                "'turnover' counts like 'exclusive' but ignores "
                "--jc-pin-max-ratio: a pin is kept only while the pool can keep "
                "it until its expected use (resume_in_s), judged nearest "
                "expected use first against the tokens no in-flight request "
                "holds less what the pool evicts in the meantime at its recent "
                "rate; a pin beyond that loses its lock and stays in the tree "
                "like any other KV. Only used with --enable-kv-operations."
            ),
            choices=["distinct", "exclusive", "turnover"],
        ),
    ] = "distinct"
    jc_admit_first_max_tokens: A[
        int,
        "Joint checkpoint: the successors of truncated requests get a prefill step of their own (no other waiting request and no chunked-prefill chunk in it) while their appended tokens total at most this many; a larger successor only goes to the head of the waiting queue. <= 0 disables the exclusive step. Only used with --enable-kv-operations.",
    ] = 512
    jc_mamba_history_slots: A[
        int,
        "Joint checkpoint on a hybrid linear-attention model: each running request keeps up to this many of its past recurrent states (one per --mamba-track-interval decode tokens, taken from the mamba pool) so a pin or truncate at an earlier position lands at most one interval before it; 0 keeps none. A slot that cannot be allocated is skipped, and the history gives slots back when the mamba pool runs short. Only used with --enable-kv-operations.",
    ] = 0

    # -------------------------------------------------------------------------
    # Hierarchical cache
    # -------------------------------------------------------------------------
    enable_hierarchical_cache: A[
        bool,
        Arg(help="Enable hierarchical cache", aliases=["--enable-hicache"]),
    ] = False
    hicache_host_memory_mode: A[
        str,
        Arg(
            help="Whether host memory is a persistent HiCache tier (cache) or a transient staging buffer between GPU and the storage backend (buffer_only). buffer_only requires --hicache-storage-backend.",
            choices=["cache", "buffer_only"],
        ),
    ] = "cache"
    hicache_ratio: A[
        Optional[float],
        "The ratio of the size of host KV cache memory pool to the size of device pool. Defaults to 2.0 in cache mode, 1.2 in buffer_only mode, or 0.2 for backup-only host-pool decode retraction.",
    ] = None
    hicache_size: A[
        int,
        "The size of host KV cache memory pool in gigabytes. Overrides --hicache-ratio in either host memory mode.",
    ] = 0
    hicache_host_memory_fraction: A[
        Optional[float],
        "Fraction of the available host memory, bounded by visible cgroup memory.max/memory.high or v1 memory limits (after a 10 GiB reserve) that the HiCache host pools of all ranks on this machine may use. Applies only when neither --hicache-ratio nor --hicache-size is set: the default ratio is then reduced until the pools fit. Lower it when several engines share a memory cgroup.",
    ] = 0.8
    hicache_write_policy: A[
        str,
        Arg(
            help="The write policy of hierarchical cache.",
            choices=["write_back", "write_through", "write_through_selective"],
        ),
    ] = "write_through"
    hicache_io_backend: A[
        str,
        Arg(
            help="The IO backend for KV cache transfer between CPU and GPU",
            choices=["direct", "kernel", "kernel_ascend"],
        ),
    ] = "kernel"
    hicache_mem_layout: A[
        str,
        Arg(
            help="The layout of host memory pool for hierarchical cache.",
            choices=[
                "layer_first",
                "page_first",
                "page_first_direct",
                "page_first_kv_split",
                "page_head",
            ],
        ),
    ] = "page_first"
    hicache_storage_backend: A[
        Optional[str],
        Arg(
            help="The storage backend for hierarchical KV cache. Built-in backends: file, mooncake, npu_memcache, hf3fs, nixl, aibrix, tensorcast, seaweedfs. For dynamic backend, use --hicache-storage-backend-extra-config to specify: backend_name (custom name), module_path (Python module path), class_name (backend class name).",
            choices=[
                "file",
                "sim",
                "mooncake",
                "npu_memcache",
                "hf3fs",
                "nixl",
                "aibrix",
                "dynamic",
                "eic",
                "simm",
                "mori",
                "shm",
                "tensorcast",
                "seaweedfs",
            ],
        ),
    ] = None
    hicache_storage_prefetch_policy: A[
        str,
        Arg(
            help="Control when prefetching from the storage backend should stop.",
            choices=["best_effort", "wait_complete", "timeout"],
        ),
    ] = "timeout"
    hicache_storage_backend_extra_config: A[
        Optional[str],
        "A dictionary in JSON string format, or a string starting with a leading '@' and a config file in JSON/YAML/TOML format, containing extra configuration for the storage backend.",
    ] = None
    hicache_storage_prefetch_retry_poll_interval: A[
        int,
        Arg(
            help=(
                "Scheduling passes a queued request waits before its storage "
                "availability check is re-issued, when the prefetch found "
                "nothing and a backup may still be committing (under load the "
                "first check can run before it does). A re-issue that waits on "
                "staging or a moved match instead goes out on the next pass. "
                "Only passes that reach prefill scheduling count. 0 disables "
                "miss retries; known-hit deferrals are always re-issued."
            ),
        ),
    ] = 8
    hicache_storage_prefetch_retry_max_attempts: A[
        int,
        Arg(
            help=(
                "Storage availability re-issues a queued request may make, paced "
                "miss polls and immediate re-issues alike; past the cap it is "
                "admitted with whatever the device holds. 0 disables re-issues."
            ),
        ),
    ] = 8

    # -------------------------------------------------------------------------
    # Unified Radix Cache
    # -------------------------------------------------------------------------
    enable_unified_cache_external_linker: A[
        bool,
        "Link UnifiedRadixCache directly to an external KV store (direct L3), with no host cache tier.",
    ] = False
    unified_cache_external_linker_backend: A[
        str,
        Arg(
            help="Storage backend for --enable-unified-cache-external-linker.",
            choices=["mooncake", "mori", "dynamic"],
        ),
    ] = "mooncake"
    unified_cache_external_linker_config: A[
        Optional[Dict[str, Any]],
        Arg(
            help=(
                "JSON configuration for the selected linker backend. Built-in "
                "backends accept storage options directly. The dynamic backend "
                "requires linker (class name), linker_module_path (Python "
                "module), and optional linker_extra_config (object). May be "
                "supplied while the linker is disabled. For built-in backends, "
                "replaces --hicache-storage-backend-extra-config when provided. "
                "The fallback to that flag for external linkers is deprecated; "
                "ordinary HiCache use of that flag is unaffected."
            ),
            type_parser=json.loads,
        ),
    ] = None
    enable_linker_mla_dedup: A[
        bool,
        "Load replicated MLA KV on rank 0 and broadcast each layer with the Mooncake linker.",
    ] = False

    # -------------------------------------------------------------------------
    # Hierarchical sparse attention
    # -------------------------------------------------------------------------
    enable_hisparse: A[bool, "Enable hierarchical sparse attention"] = False
    hisparse_config: A[
        Optional[str],
        Arg(
            help='A dictionary in JSON string format for hierarchical sparse attention configuration. Example: \'{"top_k": 2048, "device_buffer_size": 4096, "host_to_device_ratio": 2}\'',
            aliases=["--hierarchical-sparse-attention-extra-config"],
        ),
    ] = None

    # -------------------------------------------------------------------------
    # LMCache
    # -------------------------------------------------------------------------
    enable_lmcache: A[
        bool, "Using LMCache as an alternative hierarchical cache solution"
    ] = False
    lmcache_config_file: A[
        Optional[str],
        "Path to the LMCache YAML configuration file",
    ] = None

    # -------------------------------------------------------------------------
    # FlexKV
    # -------------------------------------------------------------------------
    enable_flexkv: A[
        bool,
        (
            "Route the default RadixCache through FlexKV's KVManager for "
            "host-tier (CPU / SSD / Remote) KV cache offload. Equivalent "
            "to --radix-cache-backend=flexkv but also participates in the "
            "auto-selection chain alongside --enable-lmcache."
        ),
    ] = False
    flexkv_config_file: A[
        Optional[str],
        (
            "Path to the FlexKV YAML / JSON configuration file. "
            "Equivalent to setting the FLEXKV_CONFIG_PATH environment "
            "variable."
        ),
    ] = None
