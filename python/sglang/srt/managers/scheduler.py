# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""A scheduler that manages a tensor parallel GPU worker."""

import dataclasses
import faulthandler
import logging
import math
import os
import signal
import sys
import time
from array import array
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
from http import HTTPStatus
from typing import (
    TYPE_CHECKING,
    AbstractSet,
    Any,
    Callable,
    Deque,
    Dict,
    List,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

from sglang.srt.runtime_context import (
    SpawnRanks,
    attention_backends,
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_lora,
    get_memory,
    get_mm,
    get_model,
    get_observability,
    get_parallel,
    get_schedule,
    get_serving,
    get_spec,
    mamba_track_grid,
    publish,
    spawn_world_rank,
)

from sglang.srt.utils.common import suppress_noisy_warnings  # isort: skip

suppress_noisy_warnings()

import psutil  # isort: skip
import setproctitle
import torch
import torch.distributed
from torch.distributed import barrier

if TYPE_CHECKING:
    from torch.cuda import Stream as CudaStream

try:
    from sglang.kernels.ops.mamba.triton_ops import (
        initialize_mamba_selective_state_update_backend,
    )
except ImportError:
    initialize_mamba_selective_state_update_backend = None
from sglang.srt.beam_search.coordinator import BeamCoordinator
from sglang.srt.configs.model_config import (
    ModelConfig,
    ModelImpl,
    is_deepseek_v4,
    is_minimax_sparse,
)
from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.debug_utils.pr_fix_toggle import maybe_revert_pr_fix
from sglang.srt.disaggregation import role_switch
from sglang.srt.disaggregation.checksum import KvChecksumComputer
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeTransferQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.decode_kvcache_offload_manager import (
    DecodeKVCacheOffloadManager,
)
from sglang.srt.disaggregation.encoder.receiver import create_mm_receiver
from sglang.srt.disaggregation.kv_events import uses_dynamo_format
from sglang.srt.disaggregation.prefill import (
    PrefillBootstrapQueue,
    SchedulerDisaggregationPrefillMixin,
    maybe_release_metadata_buffer,
)
from sglang.srt.disaggregation.utils import (
    DisaggregationMode,
    MetadataBuffers,
    ReqToMetadataIdxAllocator,
    TransferBackend,
    get_dsa_seed_metadata_dim,
    prepare_abort,
    unified_memory_disagg_move_gate,
)
from sglang.srt.distributed import bootstrap
from sglang.srt.distributed.parallel_state import (
    abort_distributed_environment,
)
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.moe import initialize_moe_config
from sglang.srt.layers.quantization.fp4_utils import initialize_fp4_gemm_config
from sglang.srt.layers.quantization.fp8_utils import initialize_fp8_gemm_config
from sglang.srt.layers.quantization.unquant import initialize_bf16_gemm_config
from sglang.srt.lora.lora_drainer import LoRADrainer
from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader
from sglang.srt.managers.disagg_service import maybe_create_ascend_config_store
from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
from sglang.srt.managers.io_struct import (
    AbortReq,
    ActiveRanksOutput,
    AddExternalCorpusReqInput,
    AddExternalCorpusReqOutput,
    AttachHiCacheStorageReqInput,
    AttachHiCacheStorageReqOutput,
    BatchTokenizedEmbeddingReqInput,
    BatchTokenizedGenerateReqInput,
    BeginWeightUpdateReqInput,
    CheckWeightsReqInput,
    ClearHiCacheReqInput,
    ClearHiCacheReqOutput,
    CloseSessionReqInput,
    ConfigureLoggingReq,
    ContinueGenerationReqInput,
    DestroyWeightsUpdateGroupReqInput,
    DetachHiCacheStorageReqInput,
    DetachHiCacheStorageReqOutput,
    DumperControlReqInput,
    DumperControlReqOutput,
    EndWeightUpdateReqInput,
    ExpertDistributionReq,
    ExpertDistributionReqOutput,
    ExpertDistributionReqType,
    FinishReasonDict,
    FlushCacheReqInput,
    FreezeGCReq,
    GetHiCacheL3LayoutReq,
    GetHiCacheL3LayoutReqOutput,
    GetInternalStateReq,
    GetWeightsByNameReqInput,
    HealthCheckOutput,
    InitWeightsSendGroupForRemoteInstanceReqInput,
    InitWeightsSendGroupForRemoteInstanceReqOutput,
    InitWeightsUpdateGroupReqInput,
    ListExternalCorporaReqInput,
    ListExternalCorporaReqOutput,
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterFromTensorsReqOutput,
    LoadLoRAAdapterReqInput,
    LoadLoRAAdapterReqOutput,
    MMInputsProcessError,
    OpenSessionReqInput,
    PauseGenerationReqInput,
    PauseReqInput,
    PauseReqOutput,
    PdRoleSwitchReqInput,
    PinReqInput,
    PinReqOutput,
    ProfileReq,
    ReleaseMemoryOccupationReqInput,
    RemoveExternalCorpusReqInput,
    RemoveExternalCorpusReqOutput,
    ResumeMemoryOccupationReqInput,
    ResumeReqInput,
    ResumeReqOutput,
    RpcReqInput,
    RpcReqOutput,
    ScaleElasticEPReqInput,
    ScaleElasticEPReqOutput,
    SendWeightsToRemoteInstanceReqInput,
    SendWeightsToRemoteInstanceReqOutput,
    SetInternalStateReq,
    SetPriorityReqInput,
    SetPriorityReqOutput,
    ShutdownReq,
    SlowDownReqInput,
    SlowDownReqOutput,
    TokenizedEmbeddingReqInput,
    TokenizedGenerateReqInput,
    UnloadLoRAAdapterReqInput,
    UnloadLoRAAdapterReqOutput,
    UnpinReqInput,
    UnpinReqOutput,
    UpdateWeightFromDiskReqInput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightVersionReqInput,
    UpdateWeightVersionReqOutput,
    WatermarkReqInput,
    WatermarkReqOutput,
    sock_send,
)
from sglang.srt.managers.load_snapshot import create_load_snapshot_writer
from sglang.srt.managers.min_free_slots_delayer import (
    MinFreeSlotsDelayer,
    resolve_min_free_slots,
)
from sglang.srt.managers.mm_utils import duplicate_pad_mm_input_ids
from sglang.srt.managers.multimodal_processor import get_mm_processor, import_processors
from sglang.srt.managers.overlap_utils import (
    RelayPayload,
    decide_needs_confidence_relay,
    decide_needs_cpu_seq_lens,
    resolve_forward_inputs,
)
from sglang.srt.managers.prefill_delayer import (
    PrefillDelayer,
    PrefillDelayerSinglePassExecutor,
    RecentPrefillBatchSizeTracker,
)
from sglang.srt.managers.prefix_linger import PrefixLinger
from sglang.srt.managers.prefix_reload import LoadBackDeferral, PrefixReload
from sglang.srt.managers.prefix_residency import PrefixResidencyTrace
from sglang.srt.managers.priority_reserve import PriorityReserve
from sglang.srt.managers.request_deadline import (
    arm_deadline,
    holds_for_spare_capacity,
    slots_taken_at,
    sweep_deadlines,
)
from sglang.srt.managers.schedule_batch import (
    FINISH_ABORT,
    MultimodalInputs,
    MultimodalProcessorOutput,
    NextBatchPlan,
    Req,
    ScheduleBatch,
    retract_all,
)
from sglang.srt.managers.schedule_policy import (
    CLIP_MAX_NEW_TOKENS,
    AddReqResult,
    PrefillAdder,
    SchedulePolicy,
    mamba_prefill_chunk_grid,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.dp_attn import SchedulerDPAttnAdapter
from sglang.srt.managers.scheduler_components.dynamic_chunk_sizer import (
    DynamicChunkSizer,
)
from sglang.srt.managers.scheduler_components.flush_wrapper import SchedulerFlushWrapper
from sglang.srt.managers.scheduler_components.idle_sleeper import (
    IdleSleeper,
    RustServerIdleSleeper,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.managers.scheduler_components.invariant_checker import (
    SchedulerInvariantChecker,
    create_scheduler_watchdog,
)
from sglang.srt.managers.scheduler_components.ipc_channels import SchedulerIpcChannels
from sglang.srt.managers.scheduler_components.jc_pin_valve import (
    TurnoverRate,
    aged_expected_use_at,
    select_pins_beyond_turnover,
    select_pins_to_degrade,
)
from sglang.srt.managers.scheduler_components.kv_events_publisher import (
    SchedulerKvEventsPublisher,
)
from sglang.srt.managers.scheduler_components.load_inquirer import SchedulerLoadInquirer
from sglang.srt.managers.scheduler_components.load_publisher import (
    SchedulerLoadPublisher,
)
from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.srt.managers.scheduler_components.memory_usage import (
    combine_graph_memory_usage,
)
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    RECORD_STEP_TIME,
    PrefillStats,
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.new_token_ratio_tracker import (
    NewTokenRatioTracker,
)
from sglang.srt.managers.scheduler_components.output_streamer import (
    SchedulerOutputStreamer,
)
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    SchedulerPoolStatsObserver,
)
from sglang.srt.managers.scheduler_components.profiler_manager import (
    SchedulerProfilerManager,
)
from sglang.srt.managers.scheduler_components.recv_skipper import (
    SchedulerRecvSkipper,
)
from sglang.srt.managers.scheduler_components.request_receiver import (
    SchedulerRequestReceiver,
)
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.managers.scheduler_input_blocker import SchedulerInputBlocker
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.utils import (
    EmbeddingBatchResult,
    GenerationBatchResult,
    allocate_distinct_stream,
    is_health_check_generate_req,
    validate_input_length,
)
from sglang.srt.mem_cache import kv_cache_builder
from sglang.srt.mem_cache.allocator.page_interleave import page_interleave_shard_size
from sglang.srt.mem_cache.base_prefix_cache import (
    CacheRequestOutcome,
    EvictParams,
    MatchPrefixParams,
    TreeLock,
)
from sglang.srt.mem_cache.common import (
    checkpoint_kv_cache,
    discard_kv_cache_backup,
    release_kv_cache,
)
from sglang.srt.mem_cache.events import KvEventLoraNames
from sglang.srt.mem_cache.jc_mamba_history import (
    JcMambaCapture,
    JcMambaState,
    classify_pin_target,
    select_mamba_states,
    setup_jc_hybrid,
    swap_track_slot,
    track_states,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.runner_utils.pool import prewarm_graph_pool_borrow
from sglang.srt.model_loader.utils import get_resolved_model_impl
from sglang.srt.multiplex.multiplexing_mixin import SchedulerMultiplexMixin
from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector
from sglang.srt.observability.req_time_stats import (
    flush_trace_batch,
    set_schedule_time_batch,
    set_time_batch,
)
from sglang.srt.observability.scheduler_stage_metrics import (
    SCHEDULER_STAGE_GET_NEXT_BATCH,
    SCHEDULER_STAGE_IDLE,
    SCHEDULER_STAGE_PROCESS_BATCH_RESULT,
    SCHEDULER_STAGE_PROCESS_REQUESTS,
    SCHEDULER_STAGE_RUN_BATCH,
    SCHEDULER_STAGE_SANITY_CHECK_CACHE,
    scheduler_stage_method,
)
from sglang.srt.observability.startup_time import build_scheduler_startup_time
from sglang.srt.observability.trace import process_tracing_init, trace_set_thread_info
from sglang.srt.parser.reasoning_parser import ReasoningParser
from sglang.srt.platforms import current_platform
from sglang.srt.plugins import load_plugins
from sglang.srt.rust_server.server import RustServer
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.server_args import PortArgs, ServerArgs
from sglang.srt.session.session_controller import SessionController
from sglang.srt.session.streaming_session import is_virtual_node
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_utils import validate_dflash_request
from sglang.srt.speculative.eagle_utils import (
    get_draft_recurrent_hidden_state_spec_from_config,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.srt.speculative.spec_sampling_mask import (
    validate_spec_sampling_mask_request,
)
from sglang.srt.speculative.uno_validation import validate_uno_request
from sglang.srt.state_capturer.indexer_topk import destroy_global_indexer_capturer
from sglang.srt.state_capturer.routed_experts import destroy_global_experts_capturer
from sglang.srt.utils import (
    DynamicGradMode,
    configure_gc_logger,
    configure_logger,
    freeze_gc,
    get_available_gpu_memory,
    get_bool_env_var,
    get_int_env_var,
    is_cuda,
    is_hip,
    is_mps,
    kill_itself_when_parent_died,
    rank_consensus_checker,
    require_mlp_sync,
    set_gpu_proc_affinity,
    set_random_seed,
    suppress_other_loggers,
    triton_load_watch,
)
from sglang.srt.utils.common import is_confidential_compute, is_npu
from sglang.srt.utils.hf_transformers_utils import (
    get_processor,
    get_tokenizer,
    get_tokenizer_from_processor,
    resolve_image_processor_backend,
)
from sglang.srt.utils.numa_utils import get_numa_node_if_available, numa_bind_to_node
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.srt.utils.weight_versions import (
    compute_weight_version_spans,
    record_weight_version_events,
)
from sglang.utils import TypeBasedDispatcher, get_exception_traceback

if is_mps():
    CudaStreamContext = nullcontext
    from sglang.srt.hardware_backend.mlx.scheduler_mixin import SchedulerMlxOverlapMixin
else:
    from torch.cuda import StreamContext as CudaStreamContext

    class SchedulerMlxOverlapMixin:
        pass


logger = logging.getLogger(__name__)


def _prewarm_hccl_group(device, group, device_module):
    warmup_tensor = torch.zeros(1, dtype=torch.int32, device=device)
    torch.distributed.all_reduce(warmup_tensor, group=group)
    device_module.synchronize()


# Test retract decode for debugging purposes
TEST_RETRACT = envs.SGLANG_TEST_RETRACT.get()
TEST_RETRACT_INTERVAL = envs.SGLANG_TEST_RETRACT_INTERVAL.get()
TEST_RETRACT_NO_PREFILL_BS = envs.SGLANG_TEST_RETRACT_NO_PREFILL_BS.get()


STEP_MAX_US = 2_000_000
# Pause windows kept for prefill busy accounting.
PAUSE_WINDOWS_MAX = 1024

# Min wall-clock between load publishes on the stalled no-batch path, which
# spins on_idle without sleeping. Bounds the O(queue) get_loads for both the
# DP-balancing writer and the router-facing socket.
LOAD_STALL_REFRESH_S = 0.05


@dataclasses.dataclass(frozen=True)
class _MultimodalInputBroadcast:
    inputs: Optional[MultimodalInputs] = None
    error: Optional[str] = None


class _MultimodalInputProcessingError(RuntimeError):
    pass


@dataclasses.dataclass
class JcPin:
    """Joint checkpoint: one /pin_request hold on the radix tree, or the
    short hold a truncate takes on its cut point for the request that
    continues it (keyed by that request's rid, ``successor_of`` set)."""

    lock: TreeLock
    pinned_len: int
    # time.monotonic() when taken or last renewed.
    pinned_at: float
    # time.monotonic() deadline; every hold expires.
    expires_at: float
    # Truncate hold: the rid of the request that was cut. Released once the
    # keyed request is admitted (it then holds the prefix itself) or aborted.
    successor_of: Optional[str] = None
    # Its token path [0, pinned_len) and namespace, so a degraded pin can be
    # matched again after eviction (a truncate hold's too, for the
    # memory-pressure valve to lock it again: _jc_restore_idle_drops).
    key: Optional[RadixKey] = None
    # time.monotonic() when the pressure valve dropped its lock.
    degraded_at: Optional[float] = None
    # Degraded by the memory-pressure valve (_jc_relieve_memory_pressure:
    # running or waiting requests needed the KV), not by the pin cap.
    degraded_by_memory: bool = False
    # Degraded by the turnover check (_jc_enforce_turnover: the pool could
    # not keep it until its expected use) and still judged by it: locked
    # again once the pool can keep it, while its path is all on the device.
    released_by_turnover: bool = False
    # time.monotonic() when the client expects to use the held KV again
    # (/pin_request resume_in_s); None: expires_at stands in for it under
    # --jc-pin-overflow next-use, pinned_at under expected-use.
    expected_use_at: Optional[float] = None

    def next_use(self) -> float:
        return self.expires_at if self.expected_use_at is None else self.expected_use_at


def _accumulate_decode_moment(
    totals: list[float],
    batch_size: int,
    step_us: int,
    generated: int,
) -> None:
    if batch_size <= 0 or step_us <= 0:
        return
    b = float(batch_size)
    t = float(step_us)
    g = float(generated)
    totals[0] += 1.0
    totals[1] += b
    totals[2] += t
    totals[3] += b * b
    totals[4] += b * t
    totals[5] += g


_is_npu = is_npu()
_is_hip = is_hip()


class Scheduler(
    SchedulerDisaggregationDecodeMixin,
    SchedulerDisaggregationPrefillMixin,
    SchedulerMultiplexMixin,
    SchedulerPPMixin,
    SchedulerDllmMixin,
    SchedulerMlxOverlapMixin,
):
    """A scheduler that manages a tensor parallel GPU worker."""

    # Logical-to-physical KV capacity ratio; defaults to 1 before pool init.
    kv_shard_widening: int = 1

    # Class-level default so on_idle's stall gate works even if a fork
    # overrides init_load_publisher (which would otherwise not set it).
    _last_stall_publish_ts: float = float("-inf")
    kv_checksum_computer: Optional[KvChecksumComputer] = None
    # Joint checkpoint flag; class-level default keeps the hot paths that test
    # it (get_next_batch_to_run, is_fully_idle, abort_request) inert on a
    # Scheduler built without __init__.
    enable_joint_checkpoint: bool = False
    # --priority-preempt-chunked-prefill; class-level defaults keep Schedulers
    # built without __init__ on normal admission.
    priority_preempt_chunked_prefill: bool = False
    _priority_chunk_yield_blocked: bool = False
    # --priority-decode-first; same reason.
    priority_decode_first: bool = False
    _priority_decode_first_steps: int = 0
    # --deadline-spare-slots and request deadlines; same reason.
    accept_request_deadlines: bool = False
    deadline_spare_slots: int = 0
    deadline_spare_settle_s: float = 0.0
    _deadline_slots_taken_at: float = float("-inf")
    _has_request_deadlines: bool = False
    _deadline_hold_rounds: int = 0
    # --trace-prefix-residency; same reason.
    prefix_residency_trace = PrefixResidencyTrace(enabled=False)
    # --prefix-linger-max-ms; same reason.
    prefix_linger = PrefixLinger(max_s=0.0, tree_cache=None)
    # --enable-prefix-reload; same reason.
    prefix_reload = PrefixReload(
        enabled=False, tree_cache=None, allocator=None, linger=None
    )
    priority_reserve = PriorityReserve(
        reserve_tokens=0, boundary=None, priority_sign=-1, max_new_tokens_cap=0
    )
    # Joint checkpoint P3: exclusive admit-first prefill steps allowed in a
    # row before one normal admission round (see _jc_admit_first_exclusive).
    JC_ADMIT_FIRST_MAX_CONSECUTIVE: int = 4
    # Joint checkpoint P3: how long a request that is not a truncate successor
    # may be passed by successors before it keeps its place ahead of them
    # (_jc_front_waiting_queue).
    JC_FRONT_MAX_BYPASS_S: float = 5.0
    # Joint checkpoint P3: TTL of the hold a truncate keeps on its cut point
    # until the continuing request is admitted (a backstop; admission or an
    # abort of that request normally releases it within a step).
    JC_TRUNCATE_HOLD_TTL_S: float = 30.0
    # Joint checkpoint: at most this many expired pins are remembered for a
    # later release (jc_expired_pins), oldest forgotten first; each for at most
    # --jc-pin-max-ttl-s after it expired.
    JC_EXPIRED_PINS_MAX: int = 1024
    # Joint checkpoint on a hybrid (mamba) model, set by maybe_init_jc_hybrid:
    # every hold then ends on a node holding the recurrent state at its end,
    # and one such state weighs jc_mamba_snapshot_tokens in the pin cap.
    jc_hybrid: bool = False
    jc_mamba_snapshot_tokens: int = 0
    # Joint checkpoint pin budget (--jc-pin-budget); class-level defaults keep
    # Schedulers built without __init__ on the distinct-token cap.
    jc_pin_budget: str = "distinct"
    _jc_inflight_seen: AbstractSet[str] = frozenset()
    # --jc-pin-budget turnover: the pool's eviction rate and when the pins
    # were last checked against it (_jc_enforce_turnover).
    jc_turnover: Optional[TurnoverRate] = None
    _jc_turnover_checked_at: float = 0.0
    # Arbitrary: long enough to smooth bursts of evictions, short enough to
    # follow a change of load.
    JC_TURNOVER_WINDOW_S = 10.0
    JC_TURNOVER_CHECK_S = 0.05
    jc_released_tokens_total: int = 0
    # Memory-pressure valve (_jc_relieve_memory_pressure): client pins
    # degraded and truncate holds dropped since start.
    jc_pins_mem_degraded_total: int = 0
    jc_holds_mem_dropped_total: int = 0

    def __init__(
        self,
        server_args: ServerArgs,
        port_args: PortArgs,
    ):
        # NOTE: KEEP THE FOLLOWING CODE STYLE for this function:
        # Keep __init__ as an orchestrator: sequence init_* and maybe_init_* calls
        # with minimal glue. Move substantial component-specific logic into
        # dedicated methods instead of adding inline blocks here.
        self.init_startup_timing_begin()
        self.is_initializing = True
        # init_soft_watchdog starts a daemon thread that reads these on its first tick.
        self.forward_ct: int = 0
        # Prefill tokens processed so far; used as the aging axis for the HRRN scheduling policy. Reqs snapshot this at waiting_queue entry.
        self.processed_tokens_counter: int = 0
        self.cur_batch_for_debug: Optional[ScheduleBatch] = None
        self.init_soft_watchdog()

        # Parse args
        self.server_args = server_args
        self.nccl_port = port_args.nccl_port
        self.schedule_policy = get_schedule().schedule_policy
        self.enable_priority_scheduling = get_schedule().enable_priority_scheduling
        self.abort_on_priority_when_disabled = (
            get_schedule().abort_on_priority_when_disabled
        )
        self.schedule_low_priority_values_first = (
            get_schedule().schedule_low_priority_values_first
        )
        self.priority_scheduling_preemption_threshold = (
            get_schedule().priority_scheduling_preemption_threshold
        )
        self.enable_lora = get_lora().enable_lora
        self.enable_lora_overlap_loading = get_lora().enable_lora_overlap_loading
        self.max_loras_per_batch = get_lora().max_loras_per_batch
        self.enable_overlap = (
            not get_schedule().disable_overlap_schedule and not use_mlx()
        )
        self.enable_overlap_mlx = (
            not get_schedule().disable_overlap_schedule and use_mlx()
        )
        self.enable_pdmux = get_disagg().enable_pdmux
        self.skip_tokenizer_init = get_serving().skip_tokenizer_init
        self.stream_interval = get_serving().stream_interval
        self.spec_algorithm = SpeculativeAlgorithm.from_string(
            get_spec().speculative_algorithm
        )
        self.page_size = get_schedule().page_size
        self.enable_hierarchical_cache = get_memory().enable_hierarchical_cache
        self.enable_lmcache = get_memory().enable_lmcache
        self.enable_session_radix_cache = get_memory().enable_session_radix_cache
        self.enable_joint_checkpoint = get_memory().enable_joint_checkpoint
        # Joint checkpoint: rid -> extra tree lock taken by /pin_request. The
        # lock outlives the request; /unpin_request, its TTL (checked every
        # scheduling step) or flush_cache releases it.
        self.pin_table: Dict[str, JcPin] = {}
        self.jc_pin_ttl_s = get_memory().jc_pin_ttl_s
        self.jc_pin_max_ttl_s = get_memory().jc_pin_max_ttl_s
        self.jc_pin_max_ratio = get_memory().jc_pin_max_ratio
        self.jc_pin_overflow = get_memory().jc_pin_overflow
        self.jc_pin_budget = get_memory().jc_pin_budget
        # --jc-pin-budget exclusive: the in-flight requests the cap was last
        # checked against (_jc_enforce_pin_cap).
        self._jc_inflight_seen = frozenset()
        self.jc_turnover = TurnoverRate(
            window_s=self.JC_TURNOVER_WINDOW_S, min_gap_s=self.JC_TURNOVER_CHECK_S
        )
        self._jc_turnover_checked_at = 0.0
        # /unpin_request release: tokens freed from the tree since start.
        self.jc_released_tokens_total = 0
        # Pin pressure valve: rid -> pin whose lock was dropped to make room for
        # a newer pin; a renewal re-pins what of its path is still in the tree.
        self.jc_degraded_pins: Dict[str, JcPin] = {}
        # rid -> pin whose TTL ran out, kept (lock gone) so a later
        # /unpin_request release can still free its dead path (_jc_expire_pins).
        self.jc_expired_pins: Dict[str, JcPin] = {}
        self.jc_pins_degraded_total = 0
        self.jc_pins_repinned_total = 0
        # --jc-pin-budget turnover: released pins locked again
        # (_jc_relock_released).
        self.jc_pins_relocked_total = 0
        # Memory-pressure valve: pins degraded and truncate holds dropped
        # because requests needed the KV (_jc_relieve_memory_pressure).
        self.jc_pins_mem_degraded_total = 0
        self.jc_holds_mem_dropped_total = 0
        # Joint checkpoint P5: rid -> request taken out of the decode batch by
        # pause_request or its lookahead budget. Not in waiting_queue or
        # running_batch; keeps its KV, tree lock and req_to_token row.
        self.paused_reqs: Dict[str, Req] = {}
        self.jc_pause_timeout_s = get_memory().jc_pause_timeout_s
        self.jc_admit_first_max_tokens = get_memory().jc_admit_first_max_tokens
        self._jc_admit_first_streak = 0
        self.jc_mamba_history_slots = get_memory().jc_mamba_history_slots
        # Hybrid models: rid -> pin registered for a position decode has not
        # reached yet (_jc_resolve_mamba_captures).
        self.jc_mamba_captures: Dict[str, JcMambaCapture] = {}
        self.enable_hicache_storage = get_memory().hicache_storage_backend is not None
        self.enable_unified_cache_external_linker = (
            get_memory().enable_unified_cache_external_linker
        )
        self.enable_decode_hicache = (
            get_disagg().disaggregation_decode_enable_radix_cache
            and self.enable_hierarchical_cache
        )
        self.max_recv_per_poll = envs.SGLANG_SCHEDULER_MAX_RECV_PER_POLL.get()
        self.max_new_tokens_limit = envs.SGLANG_MAX_NEW_TOKENS_LIMIT.get()
        self.enable_hisparse = get_memory().enable_hisparse
        self.attn_dp_enabled = get_parallel().attn_dp_enabled
        self.enable_unified_memory = get_memory().enable_unified_memory

        # Init model configs
        self.init_model_config()

        # Init ZBAL, switch allocator should before any torch alloc action
        self.init_zbal_on_npu()

        bootstrap.init_parallel_runtime(
            server_args=server_args,
            device=get_device().device,
            dist_port=self.nccl_port,
        )
        bootstrap.init_layer_runtime(model_config=self.model_config)

        # Init metrics stats
        self.init_metrics_collector()

        # Init inter-process communication
        self.init_ipc_channels(port_args)
        self.init_idle_sleeper()

        # Init PD-multiplexing context
        if self.enable_pdmux:
            self.init_pdmux()

        # Init tokenizer
        self.init_tokenizer()

        # Init moe config and GEMM config (FP8 GEMM, etc.)
        self.init_moe_gemm_config()

        # Init mamba backend
        self.init_mamba_backend()

        # Must precede init_model_worker: revert targets like _init_pools run during it,
        # so patching them afterwards is a no-op.
        maybe_revert_pr_fix()

        # Launch a model worker and draft model worker if using speculative decoding
        self.init_model_worker()

        if (t := envs.SGLANG_TEST_STUCK_SCHEDULER_INIT.get()) > 0:
            time.sleep(t)

        # Init cache and memory pool
        self.init_kv_event_lora_names()
        result = kv_cache_builder.build_kv_cache(
            server_args=self.server_args,
            model_config=self.model_config,
            tp_worker=self.tp_worker,
            page_size=self.page_size,
            spec_algorithm=self.spec_algorithm,
            enable_metrics=get_observability().enable_metrics,
            enable_kv_cache_events=bool(
                get_observability().kv_events_config
                and get_parallel().pp_rank == 0
                and get_parallel().attn_tp_rank == 0
                and get_parallel().attn_cp_rank == 0
            ),
            dynamo_kv_event_format=uses_dynamo_format(
                get_observability().kv_events_config
            ),
            kv_event_lora_names=self.kv_event_lora_names,
            enable_hierarchical_cache=self.enable_hierarchical_cache,
            hicache_draft_plan=(
                self.draft_worker.hicache_draft_plan
                if self.draft_worker is not None
                else None
            ),
            draft_swa_window=(
                self.draft_worker.draft_swa_window
                if self.draft_worker is not None
                else 0
            ),
        )
        self.is_hybrid_swa = result.is_hybrid_swa
        self.is_hybrid_ssm = result.is_hybrid_ssm
        self.sliding_window_size = result.sliding_window_size
        self.full_tokens_per_layer = result.full_tokens_per_layer
        self.swa_tokens_per_layer = result.swa_tokens_per_layer
        self.req_to_token_pool = result.req_to_token_pool
        self.token_to_kv_pool_allocator = result.token_to_kv_pool_allocator
        self.kv_shard_widening = page_interleave_shard_size(
            self.token_to_kv_pool_allocator
        )
        self.disable_radix_cache = result.disable_radix_cache
        self.tree_cache = result.tree_cache
        if self.enable_hierarchical_cache:
            cache_controller = self.tree_cache.cache_controller
            if cache_controller is not None:
                cache_controller.load_fence_stream = (
                    self.tp_worker.model_runner.forward_stream
                )
                cache_controller.write_fence_stream = (
                    self.tp_worker.model_runner.forward_stream
                )
                if self.enable_unified_memory:
                    # Keep device rows stable until host transfers are acknowledged.
                    # Queue reads and relocation both run on the scheduler thread.
                    self.token_to_kv_pool_allocator.set_host_transfer_move_gate(
                        lambda c=cache_controller: not c.has_inflight_device_transfers()
                    )
        self.emit_metrics_constants()
        self.maybe_init_hccl_dp_prewarm()

        if (c := self.tp_worker.model_runner.canary_manager) is not None:
            c.attach_radix_cache(self.tree_cache)

        self.init_hisparse_coordinator()

        if (
            get_disagg().disaggregation_mode == "decode"
            and get_disagg().disaggregation_decode_enable_offload_kvcache
        ):
            self.decode_offload_manager = DecodeKVCacheOffloadManager(
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                tp_group=self.dp_tp_cpu_group,
                tree_cache=self.tree_cache,
            )
        else:
            self.decode_offload_manager = None

        # Init running status
        self.init_running_status()

        # Init chunked prefill
        self.init_chunked_prefill()
        self.maybe_init_dynamic_chunk_sizer()

        # Init diffusion LLM
        self.init_diffusion_llm()

        self.init_metrics_reporter()
        self.scheduler_stage_metrics = self.metrics_reporter.scheduler_stage_metrics

        # The Rust frontend snapshots local KV-event discovery metadata while it
        # builds its typed server info, so the publisher must exist before the
        # frontend starts.
        self.init_kv_events_publisher()

        # Init schedule policy and new token estimation
        self.init_schedule_policy()
        self.init_prefix_residency_trace()
        self.init_prefix_linger()
        self.init_prefix_reload()
        self.init_priority_reserve()

        # Init watchdog, memory saver, input blocker and recv skipper
        self.init_watch_dog_memory_saver_input_blocker()

        # Init profiler
        self.init_profiler()

        # Start the embedded Rust frontend (rank 0). Must precede
        # init_disaggregation: on PD prefill the rust api listener also serves
        # the KV bootstrap registry, and the KVManagers built there register to
        # it synchronously. (The listener is bound synchronously inside launch,
        # so the registry is accepting once this returns.) Must also precede
        # the request receiver, which reads self.recv_from_tokenizer to pick
        # its ingress transport.
        self.maybe_init_rust_server()

        # Init prefill-decodedisaggregation
        self.init_disaggregation()

        # Init overlap schedule
        self.init_overlap()

        # Init Ngram Embedding
        self.maybe_init_ngram_embedding()

        # Init prefill kv split size when deterministic inference is enabled with various attention backends
        self.init_deterministic_inference_config()
        self.init_dsa_kpool_truncation_align()
        self.init_mamba_truncation_align()
        self.check_truncation_align_fits_chunk()
        self.maybe_init_jc_hybrid()
        self.init_jc_memory_pressure_valve()

        self.init_weight_updater()

        # Init request dispatcher
        self.init_request_dispatcher()

        # Init LoRA drainer for fair scheduling
        self.init_lora_drainer()

        # Init LoRA overlap loader
        self.init_lora_overlap_loader()

        # Init the grammar backend for constrained generation
        self.init_grammar_manager()

        self.maybe_init_scripted_scheduler_hook()

        self.init_request_receiver()

        self.init_dp_attn_adapter()

        self.init_pool_stats_observer()

        self.init_invariant_checker()

        self.init_load_publisher()

        self.init_load_inquirer()

        self.init_output_streamer()

        self.init_batch_result_processor()

        self.init_internal_state()

        self.init_rank_consensus_checker()

        self.is_initializing = False
        self.init_startup_timing_summary()

    def init_startup_timing_begin(self) -> None:
        self.scheduler_startup_begin = time.perf_counter()

    def init_startup_timing_summary(self) -> None:
        self.startup_time = build_scheduler_startup_time(
            target_load_weight=self.tp_worker.weight_load_time,
            draft_load_weight=(
                0.0 if self.draft_worker is None else self.draft_worker.weight_load_time
            ),
            kv_cache_allocation=self.kv_cache_allocation_time,
            scheduler_e2e=time.perf_counter() - self.scheduler_startup_begin,
            target_cuda_graph=self.tp_worker.graph_time_usage,
            draft_cuda_graph=(
                None
                if self.draft_worker is None
                else self.draft_worker.graph_time_usage
            ),
        )
        if self.rust_server is not None:
            self.rust_server.set_startup_time(self.startup_time)

    def maybe_init_hccl_dp_prewarm(self) -> None:
        if not (
            _is_npu
            and is_deepseek_v4(self.tp_worker.model_runner.model_config.hf_config)
        ):
            return

        parallel = get_parallel()
        tp_group = parallel.tp_group
        rank = (
            parallel.dp_rank if parallel.dp_rank is not None else tp_group.rank_in_group
        )
        logger.info("HCCL DP prewarm start: rank=%s", rank)
        _prewarm_hccl_group(
            device=tp_group.device,
            group=tp_group.device_group,
            device_module=tp_group.device_module,
        )
        logger.info("HCCL DP prewarm done: rank=%s", rank)

    def init_zbal_on_npu(self):
        if _is_npu:
            from sglang.srt.hardware_backend.npu.utils import init_zbal

            if get_parallel().pp_size > 1:
                logger.error("only zbal mix mode support pp_size > 1!")
            init_zbal(
                get_parallel().tp_size, get_device().gpu_id, get_parallel().tp_rank
            )  # only switch allocator if is mix mode

    def init_model_config(self):
        self.model_config = ModelConfig.from_server_args(self.server_args)
        if _is_npu:
            # make sure the page size is not larger than block_size and chunked_prefill_size on NPU backend
            # the npu backend request the defined page size to be no larger than block_size and chunked_prefill_size
            from sglang.srt.dllm.config import DllmConfig

            self.dllm_config = (  # For diffusion LLM
                DllmConfig.from_server_args(self.server_args)
                if get_exec().dllm.dllm_algorithm is not None
                else None
            )

    def init_metrics_collector(self) -> None:
        self.metrics_collector_context = SchedulerMetricsCollector.init_new(
            server_args=self.server_args,
            enable_priority_scheduling=self.enable_priority_scheduling,
            enable_lora=self.enable_lora,
            enable_hierarchical_cache=self.enable_hierarchical_cache,
        )
        self.metrics_collector = self.metrics_collector_context.collector

    def init_ipc_channels(self, port_args: PortArgs):
        is_rank_zero = (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        )
        self.ipc_channels = SchedulerIpcChannels.create(
            port_args=port_args,
            is_rank_zero=is_rank_zero,
            # The snapshot taken at construction, not a second bag read: this
            # scheduler gates its tokenizer init on the same value, and the two
            # must not be able to disagree.
            skip_tokenizer_init=self.skip_tokenizer_init,
            metrics_enabled=get_observability().enable_metrics
            and (
                get_parallel().attn_tp_rank == 0
                or get_observability().enable_metrics_for_all_schedulers
            ),
            enable_scripted_runtime=envs.SGLANG_TEST_SCRIPTED_RUNTIME.get(),
        )

        self.load_snapshot_writer = None
        self.recv_from_tokenizer = None

        if not is_rank_zero:
            return

        self.recv_from_tokenizer = self.ipc_channels.recv_from_tokenizer
        dp_rank = get_parallel().dp_rank if get_parallel().dp_rank is not None else 0
        try:
            self.load_snapshot_writer = create_load_snapshot_writer(
                port_args,
                get_parallel().num_dp_ranks,
                dp_rank,
                publish_interval=get_observability().load_snapshot_publish_interval,
            )
        except Exception as e:
            logger.warning("load snapshot writer init failed: %s", e)

    def init_idle_sleeper(self) -> None:
        if (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
            and get_device().sleep_on_idle
        ):
            self.idle_sleeper = IdleSleeper(
                sockets=[
                    self.ipc_channels.recv_from_tokenizer,
                    self.ipc_channels.recv_from_rpc,
                ],
                can_empty_cache=lambda: not self._engine_paused,
            )
        else:
            self.idle_sleeper = None

    def publish_load_snapshot(self, force: bool = False):
        """Returns the LoadSnapshot it published, or None when disabled,
        throttled, or failed — so co-located sinks (the router-facing load
        publisher) can reuse it instead of walking the queues again."""
        writer = self.load_snapshot_writer
        if writer is None:
            return None
        if not force:
            writer.publish_counter += 1
            if writer.publish_counter < writer.publish_interval:
                return None
        writer.publish_counter = 0
        try:
            load = self.load_inquirer.get_loads()
            writer.write(load)
            return load
        except Exception as e:
            logger.warning("load snapshot publish failed: %s", e)
            return None

    def init_tokenizer(self):
        server_args = self.server_args
        self.is_generation = self.model_config.is_generation

        if self.skip_tokenizer_init:
            self.tokenizer = self.processor = None
        else:
            if self.model_config.is_multimodal:
                self.processor = get_processor(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    image_processor_backend=resolve_image_processor_backend(get_mm()),
                    tokenizer_backend=get_serving().tokenizer_backend,
                    model_name=get_model().model_path,
                )
                self.tokenizer = get_tokenizer_from_processor(self.processor)
            else:
                self.tokenizer = get_tokenizer(
                    get_serving().tokenizer_path,
                    tokenizer_mode=get_serving().tokenizer_mode,
                    trust_remote_code=get_model().trust_remote_code,
                    revision=get_model().revision,
                    tokenizer_backend=get_serving().tokenizer_backend,
                )

        # Load multimodal processor for M-RoPE fallback computation.
        self._mm_processor = None
        if (
            self.model_config.is_multimodal
            and self.processor is not None
            and not get_disagg().language_model_only
        ):
            try:
                import_processors("sglang.srt.multimodal.processors")
                self._mm_processor = get_mm_processor(
                    self.model_config.hf_config,
                    server_args,
                    self.processor,
                    "default",
                    skip_mm_pool=True,
                )
            except Exception:
                logger.warning(
                    "Failed to load multimodal processor in scheduler; "
                    "M-RoPE fallback will not be available."
                )

        if get_serving().reasoning_parser and self.tokenizer:
            reasoning_parser = ReasoningParser(
                model_type=get_serving().reasoning_parser,
                stream_reasoning=False,
                tokenizer=self.tokenizer,
            )
            think_end_ids = reasoning_parser.detector.get_think_end_token_ids(
                self.tokenizer
            )
            if think_end_ids:
                self.model_config.think_end_ids = think_end_ids
                self.model_config.self_opened_think_start_ids = (
                    reasoning_parser.detector.get_self_opened_think_start_token_ids(
                        self.tokenizer
                    )
                )
            else:
                logger.warning(
                    "Reasoning parser think_end_token %r could not be encoded; "
                    "grammar-gated reasoning is disabled.",
                    reasoning_parser.detector.think_end_token,
                )

            selectable_tokens = getattr(
                reasoning_parser.detector,
                "request_selectable_think_end_tokens",
                (),
            )
            if selectable_tokens:
                selectable_sequences = []
                for end_token in selectable_tokens:
                    token_ids = self.tokenizer.encode(
                        end_token, add_special_tokens=False
                    )
                    if not token_ids:
                        raise ValueError(
                            f"Request-selectable reasoning terminator {end_token!r} "
                            "could not be encoded"
                        )
                    selectable_sequences.append(token_ids)
                self.model_config.request_selectable_think_end_id_sequences = [
                    list(sequence)
                    for sequence in dict.fromkeys(
                        tuple(sequence) for sequence in selectable_sequences
                    )
                ]

    def init_mamba_backend(self) -> None:
        if initialize_mamba_selective_state_update_backend is not None:
            initialize_mamba_selective_state_update_backend(self.server_args)

    def init_moe_gemm_config(self):
        # Use the language config already normalized by ModelConfig. Multimodal
        # wrappers expose it under different attributes (for example,
        # ``text_config`` or ``llm_config``).
        config_to_check = self.model_config.hf_text_config

        # Different MoE architectures expose the per-token expert count under
        # different attribute names (e.g. Gemma4 uses ``top_k_experts``,
        # LongCat-2.0 uses ``moe_topk``).
        moe_topk_attrs = (
            "num_experts_per_tok",
            "num_experts_per_token",
            "top_k_experts",
            "moe_top_k",
            "moe_topk",
        )
        if any(hasattr(config_to_check, attr) for attr in moe_topk_attrs):
            initialize_moe_config()

        # Initialize GEMM-related configuration for FP8 and FP4 backends.
        initialize_fp8_gemm_config()
        initialize_fp4_gemm_config()
        initialize_bf16_gemm_config()

        # This must be called after initialize_moe_config
        self.require_mlp_sync = require_mlp_sync()

    def init_tp_model_worker(self):
        worker_kwargs = dict(
            server_args=self.server_args,
            gpu_id=get_device().gpu_id,
            nccl_port=self.nccl_port,
        )

        # FIXME: move tp worker's init logic outside of the scheduler.
        if use_mlx():
            from sglang.srt.hardware_backend.mlx.tp_worker import MlxTpModelWorker

            self.tp_worker = MlxTpModelWorker(**worker_kwargs)
        else:
            from sglang.srt.managers.tp_worker import TpModelWorker

            self.tp_worker = TpModelWorker(**worker_kwargs)

    def maybe_init_draft_worker(self):
        if self.spec_algorithm.is_none():
            self.draft_worker = None
            self.external_corpus_manager = None
            return

        if (
            envs.SGLANG_ENABLE_PP_SPEC.get()
            and get_parallel().pp_size > 1
            and get_parallel().pp_rank != get_parallel().pp_size - 1
        ):
            # PP+spec: the draft model (MTP layer) needs final hidden states and
            # the lm_head, both of which live on the last PP stage only.
            self.draft_worker = None
            self.external_corpus_manager = None
            return

        # Launch a draft worker for speculative decoding. It builds its draft
        # from this process's own config: what differs for the draft — the
        # target's context length, the draft load format, its attention backend
        # — is resolved per runner, not on a config copy.
        draft_worker_kwargs = dict(
            server_args=self.server_args,
            gpu_id=get_device().gpu_id,
            nccl_port=self.nccl_port,
            target_worker=self.tp_worker,
        )

        DraftWorkerClass = self.spec_algorithm.create_worker(self.server_args)
        self.draft_worker = DraftWorkerClass(**draft_worker_kwargs)

        if self.spec_algorithm.is_ngram():
            from sglang.srt.speculative.external_corpus_manager import (
                ExternalCorpusManager,
            )

            self.external_corpus_manager = ExternalCorpusManager(
                self.draft_worker,
                self.ipc_channels.send_to_tokenizer.send_output,
            )
        else:
            self.external_corpus_manager = None

    def init_target_memory_pool(self):
        """Allocate target KV cache pools if they have not been allocated yet."""
        if (
            self.tp_worker.model_runner.memory_pool_config is not None
            and self.tp_worker.model_runner.req_to_token_pool is not None
            and self.tp_worker.model_runner.token_to_kv_pool_allocator is not None
        ):
            return
        preloaded_weights_bytes = self.tp_worker.preloaded_weights_bytes
        if self.draft_worker is not None:
            preloaded_weights_bytes += self.draft_worker.preloaded_weights_bytes
        self.tp_worker.model_runner.account_preloaded_weights(preloaded_weights_bytes)
        self.tp_worker.alloc_memory_pool(
            draft_parallel_layout=(
                self.draft_worker.draft_parallel_layout
                if self.draft_worker is not None
                else None
            )
        )

    def init_memory_pools(self):
        """Allocate KV cache pools for target and draft workers."""
        self.init_target_memory_pool()
        # Lands the retraction backend on the disagg bag before the draft
        # worker's HiCache plan reads it.
        kv_cache_builder.resolve_decode_retraction_backup(tp_worker=self.tp_worker)
        if self.draft_worker is not None:
            pool, allocator = self.tp_worker.get_memory_pool()
            self.draft_worker.alloc_memory_pool(
                memory_pool_config=self.tp_worker.model_runner.memory_pool_config,
                req_to_token_pool=pool,
                token_to_kv_pool_allocator=allocator,
            )
            self.draft_worker.init_hicache_draft_plan()

    def init_all_attention_backends(self):
        """Initialize attention backends for all workers."""
        self.tp_worker.init_attention_backends()
        if self.draft_worker is not None:
            self.draft_worker.init_attention_backends()

    # Not DynamicGradMode: tensors created under inference mode here could not
    # be written in place by the no_grad disagg event loops.
    @torch.no_grad()
    def init_all_cuda_graphs(self):
        """Capture cuda graphs for all workers."""
        self.tp_worker.init_cuda_graphs()
        if self.draft_worker is not None:
            self.draft_worker.init_cuda_graphs()

    def init_model_worker(self):
        # Load model weights.
        self.init_tp_model_worker()
        if get_model().is_startup_weight_load_overlap:
            self.tp_worker.start_startup_weight_load()
        self.maybe_init_draft_worker()

        # Prepare KV cache pools for all workers
        tic = time.perf_counter()
        self.init_memory_pools()
        self.kv_cache_allocation_time = time.perf_counter() - tic
        if self.enable_unified_memory:
            # The first compaction move must not happen while serving with a
            # full pool (see MultiEndedAllocator.prewarm_compaction); prewarm it
            # before graph capture and KV sizing account for its memory.
            self.tp_worker.model_runner.token_to_kv_pool_allocator.prewarm_compaction()

        self.init_all_attention_backends()
        self.init_all_cuda_graphs()

        model_runner = self.tp_worker.model_runner
        if model_runner.token_to_kv_pool.post_capture_active:
            kv_cache_builder.prepare_hicache_staging(
                tp_worker=self.tp_worker,
                draft_plan=(
                    self.draft_worker.hicache_draft_plan
                    if self.draft_worker is not None
                    else None
                ),
            )
        device_module = torch.get_device_module(model_runner.device)
        self.schedule_stream = None if use_mlx() else device_module.Stream(priority=0)
        # Match run_batch / _pp_launch_batch so warmup allocations stay reusable.
        forward_stream = (
            model_runner.forward_stream
            if self.enable_overlap or get_parallel().pp_size > 1 or use_mlx()
            else self.schedule_stream
        )
        with device_module.stream(forward_stream):
            prewarm_graph_pool_borrow()
            if self.draft_worker is None:
                model_runner.prewarm_sampling()
            else:
                self.draft_worker.prewarm_sampling()
        if model_runner.token_to_kv_pool.post_capture_active:
            tic = time.perf_counter()
            model_runner.post_capture_resize_kv_pool(
                draft_runners=(
                    self.draft_worker._draft_model_runners()
                    if self.draft_worker is not None
                    else ()
                )
            )
            self.kv_cache_allocation_time += time.perf_counter() - tic

        if get_model().is_startup_weight_load_overlap:
            self.tp_worker.finalize_startup_weight_load()

        # Adaptive/speculative graphs and post-capture KV sizing can consume
        # the headroom seen by the initial DeepGEMM layout budget. Refresh it
        # after these allocations, before elastic EP rejoins healthy ranks
        # that do not participate in this startup collective.
        from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
            refresh_deep_gemm_layout_memory_budget,
        )

        refresh_deep_gemm_layout_memory_budget(model_runner, only_if_initialized=True)

        if (
            get_exec().moe.elastic_ep_backend is not None
            and get_exec().moe.ep_join_mode == "recover"
        ):
            model_runner.post_capture_elastic_ep_recover()

        # Dispatch the model worker
        if self.spec_algorithm.is_none() or self.draft_worker is None:
            # PP+spec: non-last stages have no draft worker; they run the
            # verify-shaped target forward through the plain tp_worker.
            self.model_worker = self.tp_worker
        else:
            self.model_worker = self.draft_worker

        # Get token and memory info from the model worker
        (
            self.max_total_num_tokens,
            self.max_prefill_tokens,
            self.max_running_requests,
            self.max_queued_requests,
            self.max_req_len,
            self.max_req_input_len,
            self.random_seed,
            self.device,
            self.forward_stream,
            _,
            _,
            _,
        ) = self.tp_worker.get_worker_info()
        # DFlash auto-enables the legacy formula; other workloads opt in via
        # --min-free-slots-delay. Built independently of the prefill delayer.
        self.min_free_slots_delayer: Optional[MinFreeSlotsDelayer] = None
        min_free_slots = resolve_min_free_slots(
            get_schedule().min_free_slots_delay,
            self.max_running_requests,
            is_dflash_family=self.spec_algorithm.is_dflash_family(),
        )
        if min_free_slots is not None:
            self.min_free_slots_delayer = MinFreeSlotsDelayer(
                min_free_slots=min_free_slots
            )
        if not get_parallel().pp_max_micro_batch_size:
            get_context().override(
                "scheduler.pp_max_micro_batch_size_default",
                pp_max_micro_batch_size=max(
                    self.max_running_requests // get_parallel().pp_size, 1
                ),
            )

        self.tp_group = get_parallel().tp_group
        self.tp_cpu_group = self.tp_group.cpu_group
        self.attn_tp_group = get_parallel().attn_tp_group
        self.attn_tp_cpu_group = self.attn_tp_group.cpu_group
        self.attn_cp_group = get_parallel().attn_cp_group
        self.attn_cp_cpu_group = self.attn_cp_group.cpu_group
        self.pp_group = get_parallel().pp_group
        self.world_group = get_parallel().world_group

        # NOTE: dp_tp_* are request/data-plane coordination groups (not tensor collectives).
        # Entry rank is the local rank 0 in that group. Use the CPU (gloo) group to
        # broadcast VLM Python objects and avoid CUDA stream/device coupling (#11910).
        self.dp_tp_group = get_dp_tp_group()
        self.dp_tp_cpu_group = self.dp_tp_group.cpu_group

        self.pad_input_ids_func = self.tp_worker.get_pad_input_ids_func()
        set_random_seed(self.random_seed)

        # Print debug info
        self.startup_available_gpu_memory_gb = get_available_gpu_memory(
            self.device, get_device().gpu_id, empty_cache=False
        )
        if get_parallel().tp_rank == 0:
            logger.info(
                f"max_total_num_tokens={self.max_total_num_tokens}, "
                f"chunked_prefill_size={get_schedule().chunked_prefill_size}, "
                f"max_prefill_tokens={self.max_prefill_tokens}, "
                f"max_running_requests={self.max_running_requests}, "
                f"context_len={self.model_config.context_len}, "
                f"{'available_cpu_mem' if self.device == 'cpu' else 'available_gpu_mem'}="
                f"{self.startup_available_gpu_memory_gb:.2f} GB"
            )

    def emit_metrics_constants(self) -> None:
        if not get_observability().enable_metrics:
            return

        self.metrics_collector.emit_constants(
            max_total_num_tokens=self.max_total_num_tokens,
            max_total_num_tokens_swa=self.swa_tokens_per_layer,
            weight_memory_usage_gb=self.tp_worker.model_runner.weight_load_mem_usage,
            kv_cache_memory_usage_gb=(
                self.token_to_kv_pool_allocator.get_kvcache().mem_usage
            ),
            graph_memory_usage_gb=combine_graph_memory_usage(
                self.tp_worker.graph_memory_usage,
                (
                    None
                    if self.draft_worker is None
                    else self.draft_worker.graph_memory_usage
                ),
            ),
            # TODO: max_running_requests_under_SLO has no setter — dead chain.
            max_running_requests_under_SLO=None,
            page_size=self.page_size,
            num_pages=self.max_total_num_tokens
            // self.token_to_kv_pool_allocator.page_size,
            context_len=self.model_config.context_len,
            startup_available_gpu_memory_gb=self.startup_available_gpu_memory_gb,
        )

    def init_hisparse_coordinator(self) -> None:
        self.hisparse_coordinator: Optional[HiSparseCoordinator] = None
        if not self.enable_hisparse:
            return

        # Coordinator was created inside ModelRunner.initialize() before CUDA graph capture.
        self.hisparse_coordinator = self.tp_worker.model_runner.hisparse_coordinator
        self.hisparse_coordinator.set_decode_producer_stream(self.forward_stream)

    def init_running_status(self):
        self.tp_size = get_parallel().tp_size
        # Set by a runtime PD role switch to break out of the current event loop.
        self._event_loop_should_restart = False
        # Guards against concurrent/re-entrant PD role switches.
        self._pd_role_switch_in_progress = False
        # Set if a role switch tore down the old role but failed to rebuild
        # either the new or the old role; the instance can no longer serve.
        self._pd_role_switch_unhealthy = False
        # Set by the ShutdownReq handler to break the event loop for graceful shutdown.
        self.gracefully_exit = False
        self.waiting_queue: List[Req] = []
        # The running decoding batch for continuous batching
        self.running_batch: ScheduleBatch = ScheduleBatch(reqs=[], batch_is_full=False)
        # The current forward batch
        self.cur_batch_for_debug: Optional[ScheduleBatch] = None
        # The last forward batch
        self.last_batch: Optional[ScheduleBatch] = None
        self.result_queue: deque[
            tuple[ScheduleBatch, GenerationBatchResult | EmbeddingBatchResult]
        ] = deque()
        self.enable_continuous_input_polling = False
        self.enable_skip_finishing_decode = False
        self.forward_ct = 0
        self.return_health_check_ipcs: Deque[Optional[str]] = deque()
        self.flush_wrapper = SchedulerFlushWrapper(
            flush_cache=self.flush_cache,
            is_fully_idle=self.is_fully_idle,
            send_output=self.send_control_output,
        )
        self._last_logged_elastic_radix_namespace: Optional[str] = None
        self.session_controller = SessionController(self.tree_cache)
        self.forward_sleep_time = None
        self._engine_paused = False
        self._deferred_input_requests: List = []

    def init_chunked_prefill(self):
        self.chunked_prefill_size = get_schedule().chunked_prefill_size
        self.prefill_decode_interval = get_schedule().prefill_decode_interval or 0
        self._prefill_decode_interval_remaining = 0
        self.prefill_decode_interval_min_bs = (
            get_schedule().prefill_decode_interval_min_bs
        )
        uses_transformers_backend = (
            get_resolved_model_impl(self.model_config) == ModelImpl.TRANSFORMERS
        )
        if (
            self.chunked_prefill_size is not None
            and self.chunked_prefill_size > 0
            and self.model_config.is_multimodal
            and uses_transformers_backend
        ):
            logger.warning(
                "Chunked prefill is disabled for multimodal models with the "
                "Transformers backend to avoid partial multimodal chunk mismatches."
            )
            self.chunked_prefill_size = None
        elif self.chunked_prefill_size is not None and self.chunked_prefill_size <= 0:
            self.chunked_prefill_size = None
        self.chunked_req = None
        self._pending_chunked_abort_req = None
        self.is_mixed_chunk = (
            self.chunked_prefill_size is not None and get_schedule().enable_mixed_chunk
        )

    def maybe_init_dynamic_chunk_sizer(self) -> None:
        """Profile a PP prefill latency model that sizes chunks per stage."""
        self.dynamic_chunk_sizer: Optional[DynamicChunkSizer] = None
        if not (get_schedule().enable_dynamic_chunking and get_parallel().pp_size > 1):
            return
        sizer = DynamicChunkSizer(
            model_runner=self.tp_worker.model_runner,
            model_config=self.model_config,
            tree_cache=self.tree_cache,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            spec_algorithm=self.spec_algorithm,
            chunked_prefill_size=self.chunked_prefill_size,
            max_prefill_tokens=self.max_prefill_tokens,
            page_size=self.page_size,
            device=self.device,
        )
        if sizer.profile_and_fit():
            self.dynamic_chunk_sizer = sizer

    def _should_defer_prefill(self, running_batch: ScheduleBatch) -> bool:
        if self._prefill_decode_interval_remaining == 0:
            return False

        # A small running batch admits prefill every round so it can grow;
        # the interval only protects decode once the batch is large enough.
        if running_batch.batch_size() < self.prefill_decode_interval_min_bs:
            self._prefill_decode_interval_remaining = 0
            return False

        self._prefill_decode_interval_remaining -= 1
        return True

    def _arm_prefill_decode_interval(self, batch: Optional[ScheduleBatch]) -> None:
        if self.prefill_decode_interval == 0 or batch is None:
            return

        # DP attention synchronizes this flag across ranks. This keeps every
        # rank on the same prefill/decode cadence even when only one rank has
        # local prefill work. Non-DP scheduling can use the local mode directly.
        is_extend = (
            batch.is_extend_in_batch
            if self.require_mlp_sync
            else batch.forward_mode.is_extend()
        )
        if is_extend:
            self._prefill_decode_interval_remaining = self.prefill_decode_interval

    def init_metrics_reporter(self) -> None:
        # Override point for deployments that need a specialized reporter.
        self.metrics_reporter = SchedulerMetricsReporter(
            scheduler=self,
            metrics_collector_context=self.metrics_collector_context,
            metrics_collector=self.metrics_collector,
        )

    def init_schedule_policy(self):
        # Init schedule policy and new token estimation
        self.policy = SchedulePolicy(
            self.schedule_policy,
            self.tree_cache,
            self.enable_hierarchical_cache,
            self.enable_priority_scheduling,
            self.schedule_low_priority_values_first,
        )
        self.prefill_delayer: Optional[PrefillDelayer] = None
        self.prefill_bs_tracker = RecentPrefillBatchSizeTracker(
            window_size=envs.SGLANG_PREFILL_DELAYER_MAX_PREFILL_BS_WINDOW_SIZE.get()
        )
        self.max_prefill_bs: int = 0
        if get_schedule().enable_prefill_delayer:
            if get_disagg().disaggregation_mode == "decode":
                logger.info(
                    "Ignoring --enable-prefill-delayer on decode engine "
                    "(no prefill scheduling path; delayer would be a no-op)."
                )
            else:
                self.prefill_delayer = PrefillDelayer(
                    metrics_collector=(
                        self.metrics_collector
                        if self.metrics_reporter.enable_metrics
                        else None
                    ),
                    max_delay_passes=get_schedule().prefill_delayer_max_delay_passes,
                    token_usage_low_watermark=get_schedule().prefill_delayer_token_usage_low_watermark,
                    debug_log_enabled=get_parallel().attn_tp_rank == 0,
                )

        # NOTE: preemption is enabled by default for priority scheduling.
        self.enable_priority_preemption = (
            self.enable_priority_scheduling
            and not get_schedule().disable_priority_preemption
        )
        self.priority_preempt_chunked_prefill = (
            self.enable_priority_scheduling
            and get_schedule().priority_preempt_chunked_prefill
        )
        self.priority_decode_first = (
            self.enable_priority_scheduling and get_schedule().priority_decode_first
        )
        # Consecutive steps in which prefill was deferred, for the log line.
        self._priority_decode_first_steps = 0
        # A request's deadline is an order inside its priority.
        self.accept_request_deadlines = self.enable_priority_scheduling
        self.deadline_spare_slots = (
            get_schedule().deadline_spare_slots
            if self.enable_priority_scheduling
            else 0
        )
        self.deadline_spare_settle_s = get_schedule().deadline_spare_settle_ms / 1000
        # perf_counter time at which all spare slots were last seen taken.
        self._deadline_slots_taken_at = float("-inf")
        # Set by the first request that carries a deadline; the per-step
        # deadline work is skipped until then.
        self._has_request_deadlines = False
        # Consecutive prefill rounds that held a request with slack, for the log line.
        self._deadline_hold_rounds = 0
        # A yield step admitted nothing: the chunk runs next step.
        self._priority_chunk_yield_blocked = False
        # rids too long to run ahead of the current chunked request.
        self._priority_chunk_yield_refused: Set[str] = set()

        self.new_token_ratio_tracker = NewTokenRatioTracker.from_config()

    def init_prefix_residency_trace(self):
        """Create the per-request trace of prefix residency (--trace-prefix-residency)."""
        self.prefix_residency_trace = PrefixResidencyTrace(
            enabled=get_schedule().trace_prefix_residency
        )

    def init_prefix_linger(self):
        """Create the holder of finished requests' prefixes (--prefix-linger-max-ms)."""
        self.prefix_linger = PrefixLinger(
            max_s=get_schedule().prefix_linger_max_ms / 1000,
            tree_cache=self.tree_cache,
        )

    def init_prefix_reload(self):
        """Create the starter of load-backs no batch waits for (--enable-prefix-reload, --defer-load-back)."""
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        supported = (
            self.enable_hierarchical_cache
            and isinstance(self.tree_cache, UnifiedRadixCache)
            and not self.tree_cache.supports_mamba()
            and DisaggregationMode(get_disagg().disaggregation_mode)
            == DisaggregationMode.NULL
        )
        self.prefix_reload = PrefixReload(
            enabled=get_schedule().enable_prefix_reload and supported,
            deferral=LoadBackDeferral(
                enabled=get_schedule().defer_load_back and supported,
                boundary=(
                    get_schedule().defer_load_back_class
                    if self.enable_priority_scheduling
                    else None
                ),
                priority_sign=self.policy.priority_sign,
            ),
            tree_cache=self.tree_cache,
            allocator=self.token_to_kv_pool_allocator,
            linger=self.prefix_linger,
            max_new_tokens_cap=CLIP_MAX_NEW_TOKENS,
        )

    def init_priority_reserve(self):
        """Create the gate that keeps pool room for the higher priority class (--priority-reserve-tokens)."""
        self.priority_reserve = PriorityReserve(
            reserve_tokens=(
                get_schedule().priority_reserve_tokens
                if self.enable_priority_scheduling
                else 0
            ),
            boundary=get_schedule().priority_reserve_class,
            priority_sign=self.policy.priority_sign,
            max_new_tokens_cap=CLIP_MAX_NEW_TOKENS,
        )

    def init_soft_watchdog(self):
        if (x := get_device().soft_watchdog_timeout) is not None:
            self.soft_watchdog = create_scheduler_watchdog(
                self, watchdog_timeout=x, soft=True
            )

    def init_watch_dog_memory_saver_input_blocker(self):
        # Start watchdog thread
        self.watchdog = create_scheduler_watchdog(
            self, watchdog_timeout=get_device().watchdog_timeout
        )

        # Init memory saver, profiler and metric stats
        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=get_exec().features.enable_memory_saver
        )

        # Init recv skipper and input blocker
        self.recv_skipper = SchedulerRecvSkipper.maybe_create()
        self.input_blocker = (
            SchedulerInputBlocker(noop=get_parallel().attn_tp_rank != 0)
            if get_bool_env_var("SGLANG_ENABLE_COLOCATED_BATCH_GEN")
            else None
        )

        # Configure GC logger
        if envs.SGLANG_LOG_GC.get():
            configure_gc_logger()

    def init_disaggregation(self):
        self.mm_receiver = None
        self.disagg_prefill_bootstrap_queue = None
        self.disagg_prefill_inflight_queue = None
        self.disagg_decode_prealloc_queue = None
        self.disagg_decode_transfer_queue = None

        self.disaggregation_mode = DisaggregationMode(get_disagg().disaggregation_mode)
        self.transfer_backend = TransferBackend(
            get_disagg().disaggregation_transfer_backend
        )

        # In rust-server mode the KV bootstrap server is already up before the
        # PrefillBootstrapQueue's KVManager below registers to it (synchronously;
        # a failed registration only retries ~60s then logs, leaving every PD
        # request unroutable): either the rust api listener serves the HTTP
        # registry (maybe_init_rust_server runs before this method), or, for a
        # transfer backend with its own bootstrap server, the main process has
        # started that server (start_disagg_service_for_rust_server). Only the
        # ascend config store, which start_disagg_service would otherwise
        # create, is left to do here.
        if (
            self.disaggregation_mode == DisaggregationMode.PREFILL
            and self._hosts_rust_server()
        ):
            maybe_create_ascend_config_store(
                transfer_backend=self.transfer_backend,
            )

        draft_token_to_kv_pool = (
            self.draft_worker.primary_draft_kv_pool
            if self.draft_worker is not None
            else None
        )

        if self.spec_algorithm.carries_draft_hidden_states():
            # Derive the rank-uniform PD wire schema from config because only the
            # last prefill PP stage owns a draft runner.
            draft_model_config = ModelConfig.from_server_args(
                self.server_args,
                model_path=get_spec().speculative_draft_model_path,
                model_revision=get_spec().speculative_draft_model_revision,
                is_draft_model=True,
            )
            disagg_hidden_size, disagg_hidden_states_dtype = (
                get_draft_recurrent_hidden_state_spec_from_config(
                    draft_model_config, self.spec_algorithm
                )
            )
        else:
            disagg_hidden_size = 16  # minimal padding size for RDMA
            disagg_hidden_states_dtype = torch.float32

        # The PD metadata wire schema must match on P and D even when only D
        # enables spec decoding; a seedless prefill writes the invalid sentinel.
        output_dsa_topk_indices_dim = get_dsa_seed_metadata_dim(
            self.model_config.hf_config
        )

        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
        ):  # *8 headroom for MiniMax-M3; *2 for other models.
            buffer_multiplier = (
                8 if is_minimax_sparse(self.model_config.hf_config) else 2
            )
            buffer_size = (self.req_to_token_pool.size) * buffer_multiplier
            self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(
                buffer_size
            )
            self.disagg_metadata_buffers = MetadataBuffers(
                buffer_size,
                hidden_size=disagg_hidden_size,
                hidden_states_dtype=disagg_hidden_states_dtype,
                max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
                custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
                output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
                kv_checksum_enabled=get_disagg().disaggregation_enable_kv_checksum,
            )

            # The decode requests polling kv cache
            self.disagg_decode_transfer_queue = DecodeTransferQueue(
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                scheduler=self,
                tree_cache=self.tree_cache,
            )

            # The decode requests pending for pre-allocation
            self.disagg_decode_prealloc_queue = DecodePreallocQueue(
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                draft_token_to_kv_pool=draft_token_to_kv_pool,
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                scheduler=self,
                transfer_queue=self.disagg_decode_transfer_queue,
                tree_cache=self.tree_cache,
                gpu_id=get_device().gpu_id,
                bootstrap_port=get_disagg().disaggregation_bootstrap_port,
                max_total_num_tokens=self.max_total_num_tokens,
                num_reserved_decode_tokens=get_disagg().num_reserved_decode_tokens,
                transfer_backend=self.transfer_backend,
            )

        elif self.disaggregation_mode == DisaggregationMode.PREFILL:
            # *2 for the headroom.
            buffer_size = self.max_running_requests * 2
            self.req_to_metadata_buffer_idx_allocator = ReqToMetadataIdxAllocator(
                buffer_size
            )
            self.disagg_metadata_buffers = MetadataBuffers(
                buffer_size,
                hidden_size=disagg_hidden_size,
                hidden_states_dtype=disagg_hidden_states_dtype,
                max_sampling_mask_tokens=self.server_args.sampling_mask_max_tokens,
                custom_mem_pool=self.token_to_kv_pool_allocator.get_kvcache().maybe_get_custom_mem_pool(),
                output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
                kv_checksum_enabled=get_disagg().disaggregation_enable_kv_checksum,
            )

            self.disagg_prefill_bootstrap_queue = PrefillBootstrapQueue(
                token_to_kv_pool=self.token_to_kv_pool_allocator.get_kvcache(),
                draft_token_to_kv_pool=draft_token_to_kv_pool,
                req_to_metadata_buffer_idx_allocator=self.req_to_metadata_buffer_idx_allocator,
                metadata_buffers=self.disagg_metadata_buffers,
                gpu_id=get_device().gpu_id,
                bootstrap_port=get_disagg().disaggregation_bootstrap_port,
                max_total_num_tokens=self.max_total_num_tokens,
                scheduler=self,
                scheduler_stage_metrics=self.scheduler_stage_metrics,
                transfer_backend=self.transfer_backend,
            )
            # The prefill requests that are in the middle of kv sending
            self.disagg_prefill_inflight_queue: List[Req] = []
            # Requests with a sent chunk that are not yet on the inflight queue.
            self.disagg_prefill_pending_chunk_rids: Set[str] = set()

            self.enable_staging = envs.SGLANG_DISAGG_STAGING_BUFFER.get()

        if (
            self.enable_unified_memory
            and self.disaggregation_mode != DisaggregationMode.NULL
        ):
            self.token_to_kv_pool_allocator.set_disagg_move_gate(
                unified_memory_disagg_move_gate(self)
            )

        # Init mm receiver for EPD disaggregation mode
        if get_disagg().language_only and get_disagg().encoder_transfer_backend in [
            "zmq_to_scheduler",
            "mooncake",
        ]:
            self.mm_receiver = create_mm_receiver(
                self.server_args,
                dtype=self.model_config.dtype,
                hf_config=self.model_config.hf_config,
                scheduler=self,
            )

    def init_overlap(self):
        self.device_module = torch.get_device_module(self.device)

        # FutureMap is always-on: input_ids relay used in both modes.
        # Workers without the spec_v2_attn_backends override fall back to
        # target-only so the helper still produces a safe decision (no
        # accidental opt-out for unaudited shapes).
        if self.draft_worker is not None:
            attn_backends = getattr(
                self.draft_worker,
                "spec_v2_attn_backends",
                (self.tp_worker.model_runner.attn_backend,),
            )
        else:
            attn_backends = (self.tp_worker.model_runner.attn_backend,)
        needs_cpu_seq_lens = decide_needs_cpu_seq_lens(attn_backends)
        needs_confidence_relay = decide_needs_confidence_relay()
        self.future_map = self.spec_algorithm.create_future_map(
            self.device,
            self.req_to_token_pool,
            needs_cpu_seq_lens=needs_cpu_seq_lens,
            needs_confidence_relay=needs_confidence_relay,
        )

        self._confidence_budget_prepare = None
        if (
            needs_confidence_relay
            and self.enable_overlap
            and self.draft_worker is not None
        ):
            self._confidence_budget_prepare = (
                self.draft_worker.get_confidence_budget_prepare()
            )

        # If enable async D2H copy when overlap is enabled
        # Currently used by NVIDIA Confidential Computing (CC) only
        self.enable_async_d2h_copy = False
        self.async_d2h_worker = None

        if use_mlx():
            # MLX uses its own overlap loop and does not create CUDA streams,
            # but the normal non-overlap scheduler path still relays decode
            # input IDs through FutureMap.
            self.result_queue: Deque = deque()
            return

        # forward_stream_ctx / copy_stream are also used by PP (non-overlap)
        # via scheduler_pp_mixin; init unconditionally to match main.
        self.forward_stream_ctx: CudaStreamContext = self.device_module.stream(
            self.forward_stream
        )
        self.copy_stream: CudaStream = self.device_module.Stream()
        self.copy_stream_ctx: CudaStreamContext = self.device_module.stream(
            self.copy_stream
        )

        if not self.enable_overlap:
            return

        # Under NVIDIA Confidential Computing (CC) the per-step D2H result readback is
        # forced synchronous and blocks the scheduler thread at issue, serializing the
        # overlap pipeline. Offload it to a worker thread (AsyncD2HCopyWorker).
        self.enable_async_d2h_copy = is_confidential_compute()
        if self.enable_async_d2h_copy:
            from sglang.srt.managers.async_d2h_copy_worker import AsyncD2HCopyWorker

            self.async_d2h_worker = AsyncD2HCopyWorker(self.device_module)
            logger.info(
                "NVIDIA Confidential Computing (CC) detected: "
                "using async D2H copy worker to preserve overlap scheduling."
            )

        self.batch_record_buf = [None] * 2
        self.batch_record_ct = 0

    def maybe_init_ngram_embedding(self):
        self.ngram_embedding_manager = (
            self.tp_worker.model_runner.ngram_embedding_manager
        )
        self.use_ngram_embedding = self.tp_worker.model_config.use_ngram_embedding

    def init_deterministic_inference_config(self):
        """Initialize deterministic inference configuration for different attention backends."""
        if not get_exec().deterministic.enable_deterministic_inference:
            self.truncation_align_size = None
            return

        # Only flashinfer needs chunks on its prefill split tiles; triton tiles
        # keys at absolute positions (align_window_kv_to_tiles).
        backend_sizes = {
            "flashinfer": ("SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE", 4096),
        }
        prefill_backend, _ = attention_backends()
        env_var, default_size = backend_sizes.get(prefill_backend, (None, None))
        self.truncation_align_size = (
            get_int_env_var(env_var, default_size) if env_var else None
        )

    def init_dsa_kpool_truncation_align(self):
        """Kpool compress-write asserts chunked extends start on pool boundaries.
        Use the LCM to preserve any existing deterministic-inference alignment."""
        from sglang.srt.configs.model_config import (
            get_dsa_index_kpool,
            is_deepseek_dsa,
        )

        if not is_deepseek_dsa(self.model_config.hf_config):
            return

        dsa_index_kpool = get_dsa_index_kpool(self.model_config.hf_config)
        if dsa_index_kpool <= 1:
            return

        if self.truncation_align_size is None:
            self.truncation_align_size = dsa_index_kpool
        else:
            self.truncation_align_size = math.lcm(
                self.truncation_align_size, dsa_index_kpool
            )

    def init_mamba_truncation_align(self):
        """Under DCP a mamba checkpoint may only be donated where the cached
        prefix sits on the kernel chunk grid, so a chunk that stops anywhere
        else costs the request every donation it would have made after that.
        Without DCP the prefix-relative rule already donates, so leave the
        existing alignment alone. Use the LCM to preserve any alignment that
        is already set."""
        chunk_size = mamba_prefill_chunk_grid()
        if chunk_size <= 1:
            return

        if self.truncation_align_size is None:
            self.truncation_align_size = chunk_size
        else:
            self.truncation_align_size = math.lcm(
                self.truncation_align_size, chunk_size
            )

    def maybe_init_jc_hybrid(self):
        """Joint checkpoint on a hybrid linear-attention model: validate its
        mamba cache configuration, weigh a snapshot in KV tokens and give the
        request pool its per-request snapshot rings."""
        if not self.enable_joint_checkpoint or not self.tree_cache.supports_mamba():
            return
        mamba = get_exec().mamba
        setup = setup_jc_hybrid(
            pool=self.req_to_token_pool,
            kv_cache=self.token_to_kv_pool_allocator.get_kvcache(),
            max_total_num_tokens=self.max_total_num_tokens,
            history_slots=self.jc_mamba_history_slots,
            extra_buffer=mamba.enable_mamba_extra_buffer,
            lazy=mamba.enable_mamba_extra_buffer_lazy,
            int8_checkpoint=mamba.enable_int8_mamba_checkpoint,
            replayssm=mamba.enable_linear_replayssm
            or mamba.enable_linear_replayssm_spec,
            spec_enabled=not self.spec_algorithm.is_none(),
        )
        self.req_to_token_pool.jc_mamba_history = setup.history
        self.jc_mamba_snapshot_tokens = setup.snapshot_tokens
        self.jc_hybrid = True

    def init_jc_memory_pressure_valve(self):
        """Joint checkpoint: before a KV allocation fails for lack of free
        or evictable tokens (evict_from_tree_cache), degrade pins and truncate
        holds until it fits (_jc_relieve_memory_pressure)."""
        if self.enable_joint_checkpoint:
            self.tree_cache.jc_memory_pressure_hook = self._jc_on_alloc_shortfall

    def check_truncation_align_fits_chunk(self):
        """A chunk shorter than the alignment truncates to zero tokens, so a prompt
        longer than the chunk would wait in the queue forever."""
        align = self.truncation_align_size
        chunk = self.chunked_prefill_size
        if align is None or chunk is None or chunk >= align:
            return
        if self.disaggregation_mode == DisaggregationMode.DECODE:
            # A decode server never prefills a prompt.
            return
        attn_dp_size = get_parallel().attn_dp_size
        dp_note = (
            f" (--chunked-prefill-size is split across {attn_dp_size} DP attention ranks)"
            if attn_dp_size > 1
            else ""
        )
        raise ValueError(
            f"Chunked prefill is aligned to {align} tokens, but each rank's "
            f"chunked prefill size is {chunk}{dp_note}; a prompt longer than "
            f"{chunk} tokens could never be scheduled. Raise --chunked-prefill-size "
            f"to at least {align * attn_dp_size}, or, with the flashinfer backend "
            f"under deterministic inference, lower "
            f"SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE."
        )

    def init_request_dispatcher(self):
        self._request_dispatcher = TypeBasedDispatcher(
            [
                (TokenizedGenerateReqInput, self.handle_generate_request),
                (TokenizedEmbeddingReqInput, self.handle_embedding_request),
                (BatchTokenizedGenerateReqInput, self.handle_batch_generate_request),
                (BatchTokenizedEmbeddingReqInput, self.handle_batch_embedding_request),
                (FlushCacheReqInput, self.flush_wrapper.handle),
                (ClearHiCacheReqInput, self.clear_hicache_storage_wrapped),
                (AttachHiCacheStorageReqInput, self.attach_hicache_storage_wrapped),
                (DetachHiCacheStorageReqInput, self.detach_hicache_storage_wrapped),
                (AbortReq, self.abort_request),
                (OpenSessionReqInput, self.open_session),
                (CloseSessionReqInput, self.close_session),
                (PinReqInput, self.pin_request),
                (UnpinReqInput, self.unpin_request),
                (PauseReqInput, self.pause_request),
                (ResumeReqInput, self.resume_request),
                (WatermarkReqInput, self.watermark_request),
                (SetPriorityReqInput, self.set_priority),
                (
                    UpdateWeightFromDiskReqInput,
                    self.weight_updater.update_weights_from_disk,
                ),
                (
                    InitWeightsUpdateGroupReqInput,
                    self.weight_updater.init_weights_update_group,
                ),
                (
                    DestroyWeightsUpdateGroupReqInput,
                    self.weight_updater.destroy_weights_update_group,
                ),
                (
                    InitWeightsSendGroupForRemoteInstanceReqInput,
                    self.init_weights_send_group_for_remote_instance,
                ),
                (
                    SendWeightsToRemoteInstanceReqInput,
                    self.send_weights_to_remote_instance,
                ),
                (
                    BeginWeightUpdateReqInput,
                    self.weight_updater.begin_weight_update,
                ),
                (
                    EndWeightUpdateReqInput,
                    self.weight_updater.end_weight_update,
                ),
                (
                    UpdateWeightsFromDistributedReqInput,
                    self.weight_updater.update_weights_from_distributed,
                ),
                (
                    UpdateWeightsFromTensorReqInput,
                    self.weight_updater.update_weights_from_tensor,
                ),
                (
                    UpdateWeightsFromIPCReqInput,
                    self.weight_updater.update_weights_from_ipc,
                ),
                (
                    UpdateWeightVersionReqInput,
                    self.handle_update_weight_version,
                ),
                (
                    GetWeightsByNameReqInput,
                    self.weight_updater.get_weights_by_name,
                ),
                (
                    ReleaseMemoryOccupationReqInput,
                    self.weight_updater.release_memory_occupation,
                ),
                (
                    ResumeMemoryOccupationReqInput,
                    self.weight_updater.resume_memory_occupation,
                ),
                (
                    CheckWeightsReqInput,
                    self.weight_updater.check_weights,
                ),
                (SlowDownReqInput, self.slow_down),
                (PdRoleSwitchReqInput, self.handle_pd_role_switch),
                (
                    ProfileReq,
                    lambda req: self.profiler_manager._profile(req),
                ),
                (FreezeGCReq, self.handle_freeze_gc),
                (ShutdownReq, self.handle_shutdown),
                (GetInternalStateReq, self.get_internal_state),
                (SetInternalStateReq, self.set_internal_state),
                (GetHiCacheL3LayoutReq, self.get_hicache_l3_cache_layout),
                (RpcReqInput, self.handle_rpc_request),
                (ExpertDistributionReq, self.expert_distribution_handle),
                (LoadLoRAAdapterReqInput, self.load_lora_adapter),
                (
                    LoadLoRAAdapterFromTensorsReqInput,
                    self.load_lora_adapter_from_tensors,
                ),
                (UnloadLoRAAdapterReqInput, self.unload_lora_adapter),
                (PauseGenerationReqInput, self.pause_generation),
                (ContinueGenerationReqInput, self.continue_generation),
                (ConfigureLoggingReq, self.configure_logging),
                (ScaleElasticEPReqInput, self.handle_scale_elastic_ep),
                (DumperControlReqInput, self.handle_dumper_control),
                (AddExternalCorpusReqInput, self.add_external_corpus),
                (
                    RemoveExternalCorpusReqInput,
                    self.remove_external_corpus,
                ),
                (
                    ListExternalCorporaReqInput,
                    self.list_external_corpora,
                ),
            ]
        )

    def get_init_info(self) -> Dict[str, Any]:
        """Return scheduler initialization info for handshake.

        This method provides the initialization info needed by the tokenizer manager
        and other components to verify the scheduler is ready.
        """
        result_dict = {
            "status": "ready",
            "max_total_num_tokens": self.max_total_num_tokens,
            "max_req_input_len": self.max_req_input_len,
            "startup_time": self.startup_time,
        }

        result_dict["hicache_object_layout"] = self._hicache_l3_layout()

        if get_serving().grpc_port is not None and not (
            get_serving().smg_grpc_mode or get_serving().grpc_mode
        ):
            result_dict["kv_event_sources"] = (
                self.kv_events_publisher.local_kv_event_sources(
                    self.page_size * get_parallel().dcp_size
                )
            )
        return result_dict

    def release_host_resources(self) -> None:
        # Release pinned host buffers in userspace on graceful shutdown; see
        # HostKVCache.destroy. Called from run_scheduler_process's finally.
        if self.hisparse_coordinator is not None:
            self.hisparse_coordinator.destroy()
        self.tree_cache.release_host_resources()
        if self.decode_offload_manager is not None:
            self.decode_offload_manager.release_host_resources()
        destroy_global_experts_capturer()
        destroy_global_indexer_capturer()

        rank_consensus_checker.shutdown()

    def run_event_loop(self) -> None:
        """Run the scheduler's event loop.

        The event loop blocks until shutdown.
        """
        # Engine init (graph capture, warmups) is done; from here on any
        # Triton kernel device-load is a lazy first-use at serving time.
        triton_load_watch.install()
        triton_load_watch.mark_serving_started()

        if use_mlx():
            # MLX overlap uses mx.async_eval for CPU/GPU overlap,
            # not PyTorch MPS streams.
            self.metrics_reporter.start_scheduler_time_accounting()
            dispatch_event_loop(self)
            return

        if self.device == "cpu":
            self.schedule_stream.synchronize = lambda: None  # No-op for CPU
        elif (is_cuda() or _is_hip) and (
            self.enable_overlap or get_parallel().pp_size > 1
        ):
            # CUDA/HIP streams come from a fixed round-robin pool. Redraw if this
            # stream aliases forward_stream, which would eliminate scheduler
            # overlap. Only CUDA/HIP streams expose a ``cuda_stream`` handle;
            # other accelerators (e.g. NPU/XPU) skip the alias check.
            if self.schedule_stream.cuda_stream == self.forward_stream.cuda_stream:
                self.schedule_stream = allocate_distinct_stream(
                    self.device_module, (self.forward_stream,)
                )
        # The global WAR barrier fences the scheduler's next shared-buffer write
        # on the previous forward's read of the unified memory pool.
        self._war_barrier_enabled = is_cuda() or envs.SGLANG_ENABLE_WAR_BARRIER.get()
        with self.device_module.StreamContext(self.schedule_stream):
            self.metrics_reporter.start_scheduler_time_accounting()
            dispatch_event_loop(self)

    def _apply_war_barrier(self):
        # WAR: keep later schedule_stream writes behind this forward's shared reads.
        # Clearing matters: a phase that skips the publish then falls back to coarse.
        if not self._war_barrier_enabled:
            return
        runner = self.model_worker.last_shared_read_runner
        ev = runner.shared_read_done_event
        runner.shared_read_done_event = None
        if ev is not None and not envs.SGLANG_FORCE_COARSE_WAR_BARRIER.get():
            self.schedule_stream.wait_event(ev)
        else:
            self.schedule_stream.wait_stream(self.forward_stream)

    @DynamicGradMode()
    def event_loop_normal(self):
        """A normal scheduler loop."""
        while True:
            if self.gracefully_exit:
                break

            # Receive requests
            self.ingest_requests()
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch

            # Launch the current batch
            if batch:
                result = self.run_batch(batch)
                self.process_batch_result(batch, result)
            else:
                # When the server is idle, do self-check and re-init some states.
                self._sched_idled = True
                self.on_idle()

            # Update last_batch
            self.last_batch = batch
            if envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get():
                self.invariant_checker.self_check_during_busy()

    @DynamicGradMode()
    def event_loop_overlap(self):
        """A scheduler loop that overlaps the CPU processing and GPU computation."""
        self.enable_skip_finishing_decode = True
        self.result_queue: Deque[
            Tuple[ScheduleBatch, Union[GenerationBatchResult, EmbeddingBatchResult]]
        ] = deque()

        def pop_and_process():
            # Process the results of the last batch
            tmp_batch, tmp_result = self.result_queue.popleft()
            self.process_batch_result(tmp_batch, tmp_result)

        while True:
            if self.gracefully_exit:
                break

            # Receive requests
            self.ingest_requests()
            if self._engine_paused:
                self._record_scheduler_state_for_paused_engine()
                continue

            # Get the next batch to run
            plan = self.get_next_batch_to_run(
                running_batch=self.running_batch, last_batch=self.last_batch
            )
            self.running_batch = plan.running_batch
            batch = plan.batch_to_run
            self.cur_batch_for_debug = batch
            disable_overlap_for_batch = self.is_disable_overlap_for_batch(
                batch, last_batch=self.last_batch
            )

            # If we do not need to overlap the current batch with the last batch,
            # we can process the last batch immediately.
            if disable_overlap_for_batch:
                pop_and_process()
                # Opportunistic flush at the disable_overlap sync boundary:
                # forward_stream is idle (prev forward drained, next not launched),
                # so `_flush`'s non-urgent guard compacts freely. Sync-free, best-effort.
                if self.enable_unified_memory:
                    try:
                        self.token_to_kv_pool_allocator.flush_opportunistic()
                    except Exception:
                        pass

            # Launch the current batch
            if batch:
                batch_result = self.run_batch(batch)
                # Fence result processing behind this forward's shared reads.
                self._apply_war_barrier()
                self.result_queue.append((batch.copy(), batch_result))
            else:
                batch_result = None
                self._sched_idled = True

            # Process the last batch
            if self.last_batch:
                if not disable_overlap_for_batch:
                    pop_and_process()
            elif batch is None:
                # When the server is idle, do self-check and re-init some states
                self.on_idle()

            # Run sample of the current batch
            # It depends on the result of the last batch (e.g., grammar), so we run it after the last batch is processed.
            if self.is_generation:
                self.launch_batch_sample_if_needed(batch_result, batch)

            # Update last_batch
            self.last_batch = batch

            if envs.SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY.get():
                self.invariant_checker.self_check_during_busy()

    def is_disable_overlap_for_batch(
        self, batch: ScheduleBatch, last_batch: Optional[ScheduleBatch]
    ) -> bool:
        # For two consecutive prefill batches, we disable overlap to improve the TTFT of the first batch.
        # This might slightly hurt the throughput, so we use an environment variable to control it.
        # In DP attention mode, use the globally synchronized is_extend_in_batch
        # so all DP ranks make the same overlap decision (avoiding deadlock).
        # In non-DP mode, use the local forward_mode directly.
        if self.require_mlp_sync:
            is_extend = lambda b: b and b.is_extend_in_batch
        else:
            is_extend = lambda b: b and b.forward_mode.is_extend()

        batch_is_extend = is_extend(batch)
        last_batch_is_extend = is_extend(last_batch)

        disable_overlap_for_batch = (
            envs.SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP.get()
            and batch_is_extend
            and last_batch_is_extend
        )

        # Sync so the FSM advance lands before the next batch's bitmask. Permanent
        # path for host-draft algorithms, not a pending migration.
        need_grammar_sync = (
            batch
            and not batch.spec_algorithm.is_none()
            and batch.grammar_needs_sync()
            and batch.forward_mode.is_decode()
            and len(self.result_queue) > 0
        )

        # Algorithms that support grammar overlap advance the FSM inside verify()
        # via the grammar barrier (overlapping the target forward), which resolves
        # whatever result is still pending in the queue — including the
        # extend->decode boundary — so no grammar-specific overlap disable is needed.
        return disable_overlap_for_batch or need_grammar_sync

    def _advance_pending_grammar(self):
        """Grammar barrier (spec-v2 overlap): advance the FSM over any not-yet
        -processed decode result still in the queue, so a following verify()'s
        bitmask sees the previous batch's committed tokens. Invoked mid-worker
        (before generate_token_bitmask) so the CPU advance overlaps the target
        verify forward. Idempotent; no-op when the queue is empty or has no grammar.
        """
        for prev_batch, prev_result in self.result_queue:
            self.batch_result_processor.advance_grammar_fsm(prev_result, prev_batch)

    def ingest_requests(self, stop_at_pause: bool = False) -> List:
        """Receive and broadcast input, then dispatch queued requests in order.

        With stop_at_pause, retain the first pause and all following inputs
        until the caller reaches a scheduling boundary. Receiving and broadcasting
        continue each pass; all ranks retain the same suffix.

        The one place a new per-iteration input source belongs; the return
        value exists for the pipeline stages that relay requests onward.
        """
        local_reqs = []
        # Avoid re-enqueuing timeout aborts while dispatch is stopped at a pause.
        if (
            not self._deferred_input_requests
            and get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        ):
            local_reqs = self._poll_timeout_aborts()
        recv_start_ns = time.monotonic_ns()
        self._deferred_input_requests.extend(
            self.request_receiver.recv_requests(local_reqs=local_reqs)
        )

        num_requests_to_process = len(self._deferred_input_requests)
        if stop_at_pause:
            for index, req in enumerate(self._deferred_input_requests):
                if isinstance(req, PauseGenerationReqInput):
                    num_requests_to_process = index
                    break
        recv_reqs = self._deferred_input_requests[:num_requests_to_process]
        del self._deferred_input_requests[:num_requests_to_process]

        if recv_reqs:
            # Count successful receive/broadcast time as active; empty polls stay idle.
            self.metrics_reporter.record_scheduler_active(recv_start_ns)
        self.process_input_requests(recv_reqs)
        return recv_reqs

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_REQUESTS)
    def process_input_requests(self, recv_reqs: List):
        now = time.monotonic()
        self.session_controller.maybe_reap(now)

        for recv_req in recv_reqs:
            # Before any early exit, so every request releases its CUDA IPC pool slot.
            for tokenized_req in self._tokenized_requests(recv_req):
                if tokenized_req.positional_embed_overrides is not None:
                    tokenized_req.positional_embed_overrides.reconstruct(
                        get_device().gpu_id
                    )

            vmm_errors = None
            if get_mm().mm_feature_transport == "cuda_vmm":
                vmm_errors = self._materialize_cuda_vmm_inputs(recv_req)

            # Skip health check when server is busy — ongoing requests already carry health info.
            if is_health_check_generate_req(recv_req) and not self.is_fully_idle(
                for_health_check=True
            ):
                self.return_health_check_ipcs.append(
                    getattr(recv_req, "http_worker_ipc", None)
                )
                continue

            if vmm_errors is not None and any(vmm_errors):
                self._dispatch_tokenized_mm_requests(recv_req, vmm_errors)
                continue

            output = self._request_dispatcher(recv_req)
            if output is not None:
                if self.rust_server is None and isinstance(output, RpcReqOutput):
                    if self.ipc_channels.recv_from_rpc is not None:
                        sock_send(self.ipc_channels.recv_from_rpc, output)
                else:
                    self.send_control_output(output, recv_req)

        self.flush_wrapper.check_pending()
        if self.external_corpus_manager is not None:
            self.external_corpus_manager.check_pending_load()

        # A runtime PD role switch rebuilt the disaggregation structures for a new
        # role. The response has already been sent above; now break out of the
        # current (old-role) event loop so the supervisor can re-dispatch.
        if get_disagg().enable_pd_role_switch and self._event_loop_should_restart:
            self._event_loop_should_restart = False
            raise role_switch.PdRoleSwitchRestart()

    def send_abort_output(self, abort_req: AbortReq, req: Req) -> None:
        """Report a request the scheduler ends outside the output stream
        (aborted while queued, preempted, retracted or rejected)."""
        if self.rust_server is not None:
            # The zmq tokenizer socket is not consumed in Rust mode.
            self.rust_server.push_abort(abort_req, req)
        else:
            self.ipc_channels.send_to_tokenizer.send_output(abort_req, req)

    def send_control_output(self, output, recv_req) -> None:
        """Answer a control request, at dispatch or later (a deferred flush)."""
        if self.rust_server is not None:
            # Embedded Rust server: every control-request response goes
            # back through the egress ring (the zmq tokenizer socket is
            # not consumed); the Rust api_server shapes it per-endpoint.
            self.rust_server.push_control_output(recv_req, output)
        else:
            self.ipc_channels.send_to_tokenizer.send_output(output, recv_req)

    @staticmethod
    def _tokenized_requests(recv_req):
        if isinstance(
            recv_req, (TokenizedGenerateReqInput, TokenizedEmbeddingReqInput)
        ):
            return (recv_req,)
        if isinstance(
            recv_req,
            (BatchTokenizedGenerateReqInput, BatchTokenizedEmbeddingReqInput),
        ):
            return tuple(recv_req)
        return ()

    def _gather_vmm_materialization_errors(
        self, local_error: Optional[str]
    ) -> List[Optional[str]]:
        if not (
            torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and self.dp_tp_cpu_group is not None
        ):
            return [local_error]

        world_size = torch.distributed.get_world_size(group=self.dp_tp_cpu_group)
        errors = [None] * world_size
        torch.distributed.all_gather_object(
            errors,
            local_error,
            group=self.dp_tp_cpu_group,
        )
        return errors

    def _materialize_cuda_vmm_inputs(self, recv_req) -> Optional[List[Optional[str]]]:
        """Materialize each request and agree on failures across TP ranks."""
        tokenized_reqs = self._tokenized_requests(recv_req)
        if not tokenized_reqs:
            return None

        request_errors = []
        for tokenized_req in tokenized_reqs:
            # The request broadcast makes this skip consistent across ranks.
            if tokenized_req.mm_inputs is None:
                request_errors.append(None)
                continue

            local_error = None
            try:
                if not isinstance(tokenized_req.mm_inputs, MultimodalInputs):
                    tokenized_req.mm_inputs = MultimodalInputs.from_processor_output(
                        tokenized_req.mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
            except Exception as error:
                local_error = f"{type(error).__name__}: {error}"

            rank_errors = self._gather_vmm_materialization_errors(local_error)
            failed_ranks = [
                rank for rank, error in enumerate(rank_errors) if error is not None
            ]
            if failed_ranks:
                details = "; ".join(
                    f"rank {rank}: {rank_errors[rank]}" for rank in failed_ranks
                )
                error_msg = f"Multimodal feature reconstruction failed ({details})"
                logger.error(error_msg)
                if isinstance(
                    tokenized_req.mm_inputs,
                    (MultimodalInputs, MultimodalProcessorOutput),
                ):
                    for item in tokenized_req.mm_inputs.mm_items:
                        item.release_transport_proxies()
                tokenized_req.mm_inputs = None
                request_errors.append(error_msg)
            else:
                request_errors.append(None)
        return request_errors

    def _dispatch_tokenized_mm_requests(
        self, recv_req, errors: List[Optional[str]]
    ) -> None:
        tokenized_reqs = self._tokenized_requests(recv_req)
        if len(tokenized_reqs) != len(errors):
            raise RuntimeError("VMM materialization results do not match requests")
        for tokenized_req, error in zip(tokenized_reqs, errors, strict=True):
            if isinstance(tokenized_req, TokenizedGenerateReqInput):
                self.handle_generate_request(tokenized_req, mm_input_error=error)
            elif isinstance(tokenized_req, TokenizedEmbeddingReqInput):
                self.handle_embedding_request(tokenized_req, mm_input_error=error)
            else:
                raise TypeError(
                    f"Unsupported tokenized request type: {type(tokenized_req).__name__}"
                )

    def init_profiler(self) -> None:
        self.profiler_manager = SchedulerProfilerManager(
            get_forward_ct=lambda: self.forward_ct,
        )

    def init_weight_updater(self) -> None:
        self.weight_updater = SchedulerWeightUpdaterManager(
            tp_worker=self.tp_worker,
            draft_worker=self.draft_worker,
            memory_saver_adapter=self.memory_saver_adapter,
            flush_cache=self.flush_cache,
            is_fully_idle=self.is_fully_idle,
            scheduler=self,
            metrics_collector=self.metrics_collector,
        )

    def init_lora_drainer(self) -> None:
        if get_lora().lora_drain_wait_threshold > 0.0:
            self.lora_drainer = LoRADrainer(
                get_lora().max_loras_per_batch,
                get_lora().lora_drain_wait_threshold,
            )
        else:
            self.lora_drainer = None

    def init_lora_overlap_loader(self) -> None:
        if self.enable_lora_overlap_loading:
            self.lora_overlap_loader = LoRAOverlapLoader(
                self.tp_worker.model_runner.lora_manager
            )

    def init_grammar_manager(self) -> None:
        self.grammar_manager = GrammarManager(self)

    def maybe_init_scripted_scheduler_hook(self) -> None:
        if envs.SGLANG_TEST_SCRIPTED_RUNTIME.get():
            from sglang.test.scripted_runtime.scheduler_hook import (
                ScriptedSchedulerHook,
            )

            self.scripted_scheduler_hook = ScriptedSchedulerHook(
                scheduler=self,
                tokenizer_recv_proxy=self.ipc_channels.recv_from_tokenizer,
            )
        else:
            self.scripted_scheduler_hook = None

    def _hosts_rust_server(self) -> bool:
        """Whether this scheduler rank embeds the Rust server (rank 0 only) —
        and with it the server-process duties a Python ``TokenizerManager``
        would otherwise own (e.g. serving the PD KV bootstrap registry)."""
        return envs.SGLANG_RUST_SERVER.get() and (
            get_parallel().pp_rank == 0
            and get_parallel().attn_tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        )

    def maybe_init_rust_server(self) -> None:
        """Start the embedded Rust server (rank 0) if ``SGLANG_RUST_SERVER`` is
        set, and point the ingress receiver at it. All the plumbing lives in
        ``RustServer`` (scheduler_components/rust_scheduler.py)."""

        if not self._hosts_rust_server():
            # Always define the attribute: init_output_streamer and the
            # process_input_requests hook read self.rust_server unconditionally.
            self.rust_server = None
            return

        rust_server = self.get_rust_server_class().launch(self)
        self.rust_server = rust_server
        # The rust server *is* the ingress source: SchedulerRequestReceiver
        # drains its request ring (rust_server_mode) instead of a zmq socket.
        self.recv_from_tokenizer = rust_server
        # Park the idle loop on the request ring within the rank-0 rust-server
        self.idle_sleeper = RustServerIdleSleeper(
            rust_server, can_empty_cache=lambda: not self._engine_paused
        )

    def get_prefill_adder_class(self) -> type[PrefillAdder]:
        return PrefillAdder

    def get_rust_server_class(self) -> type[RustServer]:
        return RustServer

    def rust_server_tokenizer_path(self) -> str:
        return get_serving().tokenizer_path

    def init_request_receiver(self) -> None:
        self.request_receiver = SchedulerRequestReceiver(
            recv_from_tokenizer=self.recv_from_tokenizer,
            recv_from_rpc=self.ipc_channels.recv_from_rpc,
            recv_skipper=self.recv_skipper,
            input_blocker=self.input_blocker,
            mm_receiver=self.mm_receiver,
            server_args=self.server_args,
            model_config=self.model_config,
            max_recv_per_poll=self.max_recv_per_poll,
            stream_output=lambda *a, **kw: self.output_streamer.stream_output(*a, **kw),
            get_last_batch=lambda: self.last_batch,
            scripted_scheduler_hook=self.scripted_scheduler_hook,
            scheduler_stage_metrics=self.scheduler_stage_metrics,
        )

    def init_dp_attn_adapter(self) -> None:
        # Spec workers have no .model_runner of their own; the prefill graph
        # runner that votes belongs to the target model.
        target_worker = (
            self.tp_worker.target_worker
            if isinstance(self.tp_worker, BaseSpecWorker)
            else self.tp_worker
        )
        self.dp_attn_adapter = SchedulerDPAttnAdapter(
            model_runner=target_worker.model_runner,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            offload_tags=self.weight_updater.offload_tags,
            model_config=self.model_config,
            enable_overlap=self.enable_overlap,
            spec_algorithm=self.spec_algorithm,
            get_require_mlp_sync=lambda: self.require_mlp_sync,
        )

    def init_pool_stats_observer(self) -> None:
        self.pool_stats_observer = SchedulerPoolStatsObserver(
            tree_cache=self.tree_cache,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            session_controller=self.session_controller,
            hisparse_coordinator=self.hisparse_coordinator,
            is_hybrid_swa=self.is_hybrid_swa,
            is_hybrid_ssm=self.is_hybrid_ssm,
            enable_hisparse=self.enable_hisparse,
            full_tokens_per_layer=self.full_tokens_per_layer,
            swa_tokens_per_layer=self.swa_tokens_per_layer,
            # Match the allocator and radix counters' logical units.
            max_total_num_tokens=self.max_total_num_tokens * self.kv_shard_widening,
        )

    def init_invariant_checker(self) -> None:
        self.invariant_checker = SchedulerInvariantChecker(
            is_hybrid_swa=self.is_hybrid_swa,
            is_hybrid_ssm=self.is_hybrid_ssm,
            disaggregation_mode=self.disaggregation_mode,
            page_size=self.page_size,
            full_tokens_per_layer=self.full_tokens_per_layer,
            swa_tokens_per_layer=self.swa_tokens_per_layer,
            max_total_num_tokens=self.max_total_num_tokens * self.kv_shard_widening,
            tree_cache=self.tree_cache,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            req_to_token_pool=self.req_to_token_pool,
            pool_stats_observer=self.pool_stats_observer,
            get_last_batch=lambda: self.last_batch,
            get_running_batch=lambda: self.running_batch,
            get_chunked_req=lambda: self.chunked_req,
            scheduler_stage_metrics=self.scheduler_stage_metrics,
        )

    def init_rank_consensus_checker(self) -> None:
        groups = []
        if self.attn_cp_group is not None and self.attn_tp_group is not None:
            groups += [self.attn_cp_group, self.attn_tp_group]
        else:
            groups += [self.tp_group]
        if self.pp_group is not None:
            groups += [self.pp_group]
        rank_consensus_checker.configure(groups)

    def init_kv_event_lora_names(self) -> None:
        """Init the table that maps lora_id to adapter name for KV events."""
        self.kv_event_lora_names = KvEventLoraNames.from_lora_refs(
            get_lora().lora_paths
        )

    def init_kv_events_publisher(self) -> None:
        self.kv_events_publisher = SchedulerKvEventsPublisher(
            kv_events_config=get_observability().kv_events_config,
            tree_cache=self.tree_cache,
            send_metrics_from_scheduler=self.ipc_channels.send_metrics_from_scheduler,
            max_running_requests=self.max_running_requests,
            max_total_num_tokens=self.max_total_num_tokens,
            get_stats=lambda: self.metrics_reporter.stats,
        )

    def init_load_publisher(self) -> None:
        # Router-facing load reporting; rank gating and no-op fallback live
        # inside the component. Same interval as the DP-balancing writer so
        # the two fire in phase and the load sink always reuses that snapshot
        # instead of walking the queues itself.
        self.load_publisher = SchedulerLoadPublisher(
            kv_events_config=get_observability().kv_events_config,
            load_publish_endpoint=get_observability().load_publish_endpoint,
            publish_interval=get_observability().load_snapshot_publish_interval,
        )

    def init_load_inquirer(self) -> None:
        self.total_prefill_uncached_tokens = 0
        self.total_prefill_busy_us = 0
        self.decode_moment_totals: list[float] = [0.0] * 6
        self._prev_step: Optional[Tuple[int, float, bool]] = None
        self._prev_prefill_end_ts: Optional[float] = None
        self._sched_idled = False
        # Closed pause windows a later prefill step may still overlap; not busy time.
        self._pause_intervals: Deque[Tuple[float, float]] = deque(
            maxlen=PAUSE_WINDOWS_MAX
        )
        self._pause_started_at: Optional[float] = None
        self.load_inquirer = SchedulerLoadInquirer(
            disaggregation_mode=self.disaggregation_mode,
            server_args=self.server_args,
            # The worker reports logical DCP capacity; add KV shard widening.
            max_total_num_tokens=self.max_total_num_tokens * self.kv_shard_widening,
            max_running_requests=self.max_running_requests,
            pool_stats_observer=self.pool_stats_observer,
            tp_worker=self.tp_worker,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            spec_algorithm=self.spec_algorithm,
            get_running_batch=lambda: self.running_batch,
            get_waiting_queue=lambda: self.waiting_queue,
            waiting_queue_prefix_matched=lambda: (
                self.policy.waiting_queue_prefix_matched(self.waiting_queue)
            ),
            get_recent_cache_hit_rate=lambda: (
                self.metrics_reporter.recent_cache_hit_rate
            ),
            get_stats=lambda: self.metrics_reporter.stats,
            get_chunked_req=lambda: self.chunked_req,
            get_disagg_prefill_bootstrap_queue=lambda: (
                self.disagg_prefill_bootstrap_queue
            ),
            get_disagg_prefill_inflight_queue=lambda: (
                self.disagg_prefill_inflight_queue
            ),
            get_disagg_decode_prealloc_queue=lambda: self.disagg_decode_prealloc_queue,
            get_disagg_decode_transfer_queue=lambda: self.disagg_decode_transfer_queue,
            get_spec_total_num_accept_tokens=lambda: (
                self.metrics_reporter.spec_total_num_accept_tokens
            ),
            get_spec_total_num_forward_ct=lambda: (
                self.metrics_reporter.spec_total_num_forward_ct
            ),
            get_total_prefill_uncached_tokens=lambda: (
                self.total_prefill_uncached_tokens
            ),
            get_total_prefill_busy_us=lambda: self.total_prefill_busy_us,
            get_decode_moment_totals=lambda: self.decode_moment_totals,
            get_waiting_storage_span=self.tree_cache.waiting_storage_span,
        )

    def init_output_streamer(self) -> None:
        self.output_streamer = self.get_output_streamer_class()(
            send_to_detokenizer=self.ipc_channels.send_to_detokenizer,
            tree_cache=self.tree_cache,
            server_args=self.server_args,
            is_generation=self.is_generation,
            spec_algorithm=self.spec_algorithm,
            disaggregation_mode=self.disaggregation_mode,
            enable_hicache_storage=lambda: (
                self.enable_hicache_storage or self.enable_lmcache
            ),
            rust_server=self.rust_server,
        )

    def get_output_streamer_class(self) -> type[SchedulerOutputStreamer]:
        return SchedulerOutputStreamer

    def init_beam_coordinator(self) -> None:
        self.beam_coordinator = BeamCoordinator(
            model_config=self.model_config,
            spec_algorithm=self.spec_algorithm,
            dllm_enabled=self.dllm_config is not None,
            max_req_len=self.max_req_len,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            future_map=self.future_map,
        )

    def init_batch_result_processor(self) -> None:
        self.init_beam_coordinator()
        self.batch_result_processor = SchedulerBatchResultProcessor(
            is_generation=self.is_generation,
            disaggregation_mode=self.disaggregation_mode,
            enable_overlap=self.enable_overlap,
            enable_overlap_mlx=self.enable_overlap_mlx,
            model_config=self.model_config,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            hisparse_coordinator=self.hisparse_coordinator,
            req_to_token_pool=self.req_to_token_pool,
            decode_offload_manager=self.decode_offload_manager,
            metrics_collector=self.metrics_collector,
            metrics_reporter=self.metrics_reporter,
            draft_worker=self.draft_worker,
            model_worker=self.model_worker,
            logprob_result_processor=SchedulerLogprobResultProcessor(
                model_config=self.model_config
            ),
            output_streamer=self.output_streamer,
            beam_coordinator=self.beam_coordinator,
            abort_request=self.abort_request,
        )

    def init_internal_state(self) -> None:
        self.internal_state = SchedulerInternalStateController(
            scheduler=self,
            record_step_time=RECORD_STEP_TIME,
        )

    def init_req_max_new_tokens(self, req):
        input_len = len(req.origin_input_ids)
        max_new_tokens = (
            req.sampling_params.max_new_tokens
            if req.sampling_params.max_new_tokens is not None
            else 1 << 30
        )
        if self.max_new_tokens_limit is not None and self.max_new_tokens_limit > 0:
            if max_new_tokens > self.max_new_tokens_limit:
                logger.warning(
                    f"Capping max_new_tokens of request {req.rid} to "
                    f"SGLANG_MAX_NEW_TOKENS_LIMIT={self.max_new_tokens_limit} "
                    f"(requested: {req.sampling_params.max_new_tokens})."
                )
            max_new_tokens = min(max_new_tokens, self.max_new_tokens_limit)

        # Keep this bound consistent with PrefillAdder's admission budget.
        max_new_tokens = max(
            0,
            min(
                max_new_tokens,
                self.max_req_len - input_len - 1,
            ),
        )
        # PrefillAdder reserves one page per shard; the allocator reserves one.
        # Subtract the other N - 1 pages to keep queue admission schedulable.
        token_capacity = (
            self.max_total_num_tokens * self.kv_shard_widening
            - self.page_size * (self.kv_shard_widening - 1)
        )
        max_new_tokens = self.token_to_kv_pool_allocator.max_new_tokens_for_memory(
            input_len,
            max_new_tokens,
            token_capacity=token_capacity,
            sliding_window_size=self.sliding_window_size,
            chunk_size=self.chunked_prefill_size,
        )
        if max_new_tokens is None:
            req.set_finish_with_abort(
                f"Request prompt exceeds the KV memory budget: input_len={input_len}."
            )
            max_new_tokens = 0

        req.sampling_params.max_new_tokens = max(0, max_new_tokens)
        # Clipping above can push max_new_tokens below min_new_tokens, which
        # would suppress EOS for the whole generation. Restore the invariant.
        if req.sampling_params.min_new_tokens > req.sampling_params.max_new_tokens:
            req.sampling_params.min_new_tokens = req.sampling_params.max_new_tokens

    def _process_and_broadcast_mm_inputs(
        self,
        raw_mm_inputs,
    ):
        """Materialize MultimodalInputs once on the entry rank and broadcast to others.

        Entry rank:
        - constructs MultimodalInputs.from_processor_output() once
        - broadcasts to other ranks in self.cpu_group (if world_size > 1)

        Non-entry ranks:
        - receive the object via broadcast (if world_size > 1)
        - otherwise (single-rank / no group) fall back to local from_processor_output

        Returns:
            MultimodalInputs | None

        Raises:
            _MultimodalInputProcessingError: The entry rank could not build the
                request's multimodal inputs. The same error is broadcast to all
                ranks before it is raised.
        """
        if raw_mm_inputs is None:
            return None

        group_world_size = 1
        try:
            if (
                torch.distributed.is_available()
                and torch.distributed.is_initialized()
                and self.dp_tp_cpu_group is not None
            ):
                group_world_size = torch.distributed.get_world_size(
                    group=self.dp_tp_cpu_group
                )
        except Exception as e:
            logger.warning(
                f"Failed to get world size in mm_inputs handling with {e}, fallback to 1."
            )

        # In case tp size > 1, all the Scheduler TP ranks runs the duplicated computing
        # process in CPU which occupies the main thread CPU cycle. This computing logic
        # merely needs to be run on TP0 and be broadcast to other TP ranks.
        # Since the Scheduler is single-threaded, any large CPU cost will impact
        # handling of other messages. For example, CPU hits 99.9% can significantly
        # increase the CUDA kernel launch time.
        result = None
        if self.dp_tp_group.rank_in_group == 0:
            try:
                result = _MultimodalInputBroadcast(
                    inputs=MultimodalInputs.from_processor_output(
                        raw_mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
                )
            except Exception as error:
                result = _MultimodalInputBroadcast(
                    error=(
                        "Multimodal input processing failed on the TP entry rank: "
                        f"{type(error).__name__}: {error}"
                    )
                )

            # Broadcast either the prepared inputs or the request-local error.
            if group_world_size > 1:
                obj_list = [result]
                torch.distributed.broadcast_object_list(
                    obj_list,
                    src=self.dp_tp_group.first_rank,
                    group=self.dp_tp_cpu_group,
                )
                result = obj_list[0]
        else:
            # Non-entry ranks: receive if group size > 1; otherwise materialize locally.
            if group_world_size > 1:
                obj_list = [None]
                torch.distributed.broadcast_object_list(
                    obj_list,
                    src=self.dp_tp_group.first_rank,
                    group=self.dp_tp_cpu_group,
                )
                result = obj_list[0]
            else:
                result = _MultimodalInputBroadcast(
                    inputs=MultimodalInputs.from_processor_output(
                        raw_mm_inputs,
                        requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
                    )
                )

        if result.error is not None:
            raise _MultimodalInputProcessingError(result.error)
        return result.inputs

    def _get_multimodal_inputs(self, mm_inputs):
        if isinstance(mm_inputs, MMInputsProcessError):
            raise _MultimodalInputProcessingError(mm_inputs.message)
        if isinstance(mm_inputs, MultimodalInputs):
            return mm_inputs

        if get_mm().enable_broadcast_mm_inputs_process:
            return self._process_and_broadcast_mm_inputs(mm_inputs)
        return MultimodalInputs.from_processor_output(
            mm_inputs,
            requires_mm_token_modalities=self.model_config.requires_mm_token_modalities,
        )

    @staticmethod
    def _try_apply_padded_mm_input_ids(recv_req, req, image_inputs) -> bool:
        """setup origin_input_ids with trying to reuse existing MultimodalInputs.padded_input_ids first,
        if absent, call pad_input_ids_func"""
        padded_input_ids = image_inputs.padded_input_ids
        if padded_input_ids is None or recv_req.input_ids is None:
            return False

        recv_input_len = len(recv_req.input_ids)
        if len(padded_input_ids) != recv_input_len:
            return False

        prefix_len = len(req.origin_input_ids) - recv_input_len
        if prefix_len < 0:
            return False

        padded_input_ids = array("q", padded_input_ids)
        if prefix_len == 0:
            req.origin_input_ids = padded_input_ids
        else:
            req.origin_input_ids = req.origin_input_ids[:prefix_len] + padded_input_ids
        return True

    def _maybe_compute_mrope_positions(self, req) -> None:
        """Compute M-RoPE positions when they are missing (e.g. gRPC preprocessed path)."""
        if self._mm_processor is None:
            return
        mm = req.multimodal_inputs
        if mm is None or mm.mrope_positions is not None:
            return

        mrope_positions, mrope_position_delta = (
            self._mm_processor.compute_mrope_positions(
                req.origin_input_ids, mm.mm_items
            )
        )
        if mrope_positions is not None:
            mm.mrope_positions = mrope_positions
            mm.mrope_position_delta = mrope_position_delta

    def _record_kv_event_lora_name(self, req: Req, lora_name: Optional[str]) -> None:
        # Keyed by the final extra_key, so it must run after elastic namespacing.
        # Only a cache whose events are taken prunes the table.
        if (
            self.kv_events_publisher.enable_kv_cache_events
            and self.tree_cache.supports_prefix_sharing()
        ):
            self.kv_event_lora_names.register(req, lora_name)

    def _maybe_namespace_elastic_radix_cache(self, req: Req) -> None:
        if (
            get_exec().moe.elastic_ep_backend is None
            or not self.tree_cache.supports_prefix_sharing()
        ):
            return

        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        inst = ElasticEPStateManager.instance()
        if inst is None:
            return

        namespace = f"elastic_ep_size={ElasticEPStateManager.get_effective_ep_size()}"
        if req.extra_key:
            req.extra_key = f"{req.extra_key}|{namespace}"
        else:
            req.extra_key = namespace

        if self._last_logged_elastic_radix_namespace != namespace:
            self._last_logged_elastic_radix_namespace = namespace
            logger.debug(
                "[Elastic EP][scale] radix cache namespace is now %s",
                namespace,
            )

    def _maybe_clear_mm_inputs(self, batch: ScheduleBatch) -> None:
        for req in batch.reqs:
            if not req.finished() or not (mm_inputs := req.multimodal_inputs):
                continue
            # For session requests, keep mm_inputs for the next request
            if req.session:
                if isinstance(req.finished_reason, FINISH_ABORT):
                    req.release_mm_inputs_on_abort()
                continue
            # For non-session requests, clear features and mm_inputs
            mm_inputs.release_features()
            req.multimodal_inputs = None

    def _create_generation_req(
        self, recv_req: TokenizedGenerateReqInput, *args, **kwargs
    ) -> Req:
        """Extension point for request-local state, including session requests."""
        return Req(*args, **kwargs)

    def handle_generate_request(
        self,
        recv_req: TokenizedGenerateReqInput,
        *,
        mm_input_error: Optional[str] = None,
    ):
        with ExitStack() as mm_cleanup:
            if isinstance(
                recv_req.mm_inputs, (MultimodalInputs, MultimodalProcessorOutput)
            ):
                for item in recv_req.mm_inputs.mm_items:
                    mm_cleanup.callback(item.release_transport_proxies)
            self._handle_generate_request(
                recv_req, mm_cleanup, mm_input_error=mm_input_error
            )

    def _handle_generate_request(
        self,
        recv_req: TokenizedGenerateReqInput,
        mm_cleanup: ExitStack,
        *,
        mm_input_error: Optional[str] = None,
    ):
        # Route: normal request / session request / session-not-found
        session_id = (
            recv_req.session_params.id if recv_req.session_params is not None else None
        )
        if recv_req.bootstrap_port is None:
            recv_req.bootstrap_port = get_disagg().disaggregation_bootstrap_port
        # Radix-native sessions use only the top-level session_id.
        radix_native_session = (
            recv_req.session_id is not None and self.enable_session_radix_cache
        )

        if session_id is None or radix_native_session:
            # Normal non-session request, or a radix-native session request
            if recv_req.input_embeds is not None:
                # Generate fake input_ids based on the length of input_embeds
                seq_length = len(recv_req.input_embeds)
                recv_req.input_ids = array("q", [1]) * seq_length

            is_beam = BeamCoordinator.request_beam_width(recv_req) > 1
            req = self._create_generation_req(
                recv_req,
                recv_req.rid,
                recv_req.input_text,
                recv_req.input_ids,
                recv_req.sampling_params,
                return_logprob=recv_req.return_logprob,
                top_logprobs_num=recv_req.top_logprobs_num,
                token_ids_logprob=recv_req.token_ids_logprob,
                return_sampling_mask=recv_req.return_sampling_mask,
                sampling_logprobs_mode=recv_req.sampling_logprobs_mode,
                return_flat_raw_top_logprobs=recv_req.return_flat_raw_top_logprobs,
                stream=recv_req.stream,
                lora_id=recv_req.lora_id,
                session_id=recv_req.session_id,
                input_embeds=recv_req.input_embeds,
                positional_embed_overrides=recv_req.positional_embed_overrides,
                token_type_ids=recv_req.token_type_ids,
                custom_logit_processor=recv_req.custom_logit_processor,
                require_reasoning=recv_req.require_reasoning,
                return_hidden_states=recv_req.return_hidden_states,
                return_routed_experts=recv_req.return_routed_experts,
                routed_experts_start_len=recv_req.routed_experts_start_len,
                return_indexer_topk=recv_req.return_indexer_topk,
                eos_token_ids=self.model_config.hf_eos_token_id,
                bootstrap_host=recv_req.bootstrap_host,
                bootstrap_port=recv_req.bootstrap_port,
                bootstrap_room=recv_req.bootstrap_room,
                disagg_mode=self.disaggregation_mode,
                routed_dp_rank=recv_req.routed_dp_rank,
                disagg_prefill_dp_rank=recv_req.disagg_prefill_dp_rank,
                kv_hints=recv_req.kv_hints,
                vocab_size=self.model_config.vocab_size,
                priority=recv_req.priority,
                metrics_collector=(
                    self.metrics_collector
                    if self.metrics_reporter.enable_metrics
                    else None
                ),
                routing_key=recv_req.routing_key,
                extra_key=recv_req.extra_key,
                cache_salt=recv_req.cache_salt,
                http_worker_ipc=recv_req.http_worker_ipc,
                dllm_config=self.dllm_config,
                time_stats=recv_req.time_stats,
                multi_item_delimiter_indices=recv_req.multi_item_delimiter_indices,
                token_indices_to_pool=recv_req.token_indices_to_pool,
            )
            req.tokenizer = self.tokenizer
            if self.accept_request_deadlines and recv_req.deadline is not None:
                arm_deadline(req, recv_req.deadline, now=time.perf_counter())
                self._has_request_deadlines = True
            self.prefix_linger.arm(req, linger_ms=recv_req.linger_ms)
            self.prefix_reload.arm(req, reload_only=recv_req.reload_only)

            if radix_native_session:
                req.session_generation = self.tree_cache.ensure_session_generation(
                    recv_req.session_id
                )

            if is_beam:
                error_msg = self.beam_coordinator.validate_and_init(req, recv_req)
                if error_msg:
                    logger.error(error_msg)
                    prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
                    self.output_streamer.stream_output([req], req.return_logprob)
                    return

            if self.disaggregation_mode != DisaggregationMode.NULL:
                # Invalid request for disaggregated mode
                if (
                    recv_req.bootstrap_room is None
                    and self.transfer_backend != TransferBackend.FAKE
                ):
                    error_msg = (
                        f"Invalid request: Disaggregated request received without "
                        f"bootstrap room id. {req.rid=}"
                    )
                    logger.error(error_msg)
                    if not envs.SGLANG_RUST_SERVER.get():
                        recv_req.time_stats.trace_ctx.abort(
                            abort_info={"reason": error_msg}
                        )
                    prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
                    self.output_streamer.stream_output([req], req.return_logprob)
                    return

        elif (
            session_id in self.session_controller
            and not self.session_controller.get(session_id).close_on_finish
        ):
            # Session exists and is not closing: create request from session
            session = self.session_controller.get(session_id)
            req = session.create_req(
                recv_req,
                self.tokenizer,
                self.model_config.vocab_size,
                eos_token_ids=self.model_config.hf_eos_token_id,
                disagg_mode=self.disaggregation_mode,
                req_factory=partial(self._create_generation_req, recv_req),
            )
            if self.enable_session_radix_cache:
                req.session_generation = self.tree_cache.ensure_session_generation(
                    session_id
                )
            # TODO: set trace context
            if self.metrics_reporter.enable_metrics:
                req.time_stats.set_metrics_collector(self.metrics_collector)
            if isinstance(req.finished_reason, FINISH_ABORT):
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        else:
            # Session not found, or session is closing
            if session_id in self.session_controller:
                error_msg = (
                    f"Invalid request: close was requested for session {session_id}"
                )
            else:
                error_msg = f"Invalid request: session id {session_id} does not exist"
            req = self._create_generation_req(
                recv_req,
                recv_req.rid,
                recv_req.input_text,
                recv_req.input_ids,
                recv_req.sampling_params,
                vocab_size=self.model_config.vocab_size,
                http_worker_ipc=recv_req.http_worker_ipc,
            )
            req.tokenizer = self.tokenizer
            req.set_finish_with_abort(error_msg)
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if recv_req.pp_prefetch_ticketed is True:
            self.tree_cache.bind_prefetch_ticket(req.rid)
        self._maybe_namespace_elastic_radix_cache(req)
        self._record_kv_event_lora_name(req, recv_req.lora_name)

        if mm_input_error is not None:
            req.set_finish_with_abort(
                mm_input_error,
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                err_type="InternalServerError",
            )
            self.init_req_max_new_tokens(req)
            self._add_request_to_queue(req)
            return

        if error_msg := self.validate_dllm_request(req):
            abort_req = _make_abort_req(
                req,
                finished_reason={
                    "type": "abort",
                    "status_code": HTTPStatus.BAD_REQUEST,
                    "message": error_msg,
                },
            )
            req.time_stats.trace_ctx.abort(abort_info=abort_req.finished_reason)
            self.send_abort_output(abort_req, req)
            return

        if self.spec_algorithm.is_dflash_family():
            error_msg = validate_dflash_request(req, self.enable_overlap)
            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        if self.spec_algorithm.is_uno():
            error_msg = validate_uno_request(req)
            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        if req.return_sampling_mask:
            if (
                self.disaggregation_mode != DisaggregationMode.NULL
                and not self.disagg_metadata_buffers.enable_sampling_mask
            ):
                self._reject_sampling_mask_request(
                    req,
                    "return_sampling_mask requires "
                    "SGLANG_ENABLE_DISAGG_SAMPLING_MASK=1 on both prefill and "
                    "decode servers when using disaggregated serving.",
                )
                return
            top_k = req.sampling_params.top_k
            sampling_mask_cap = self.server_args.sampling_mask_max_tokens
            if top_k != 1 and not (1 < top_k <= sampling_mask_cap):
                error_msg = (
                    "return_sampling_mask requires top_k=1 for greedy sampling "
                    f"or finite 1 < top_k <= {sampling_mask_cap}; got top_k="
                    f"{top_k}. Lower top_k or increase "
                    "--sampling-mask-max-tokens."
                )
                self._reject_sampling_mask_request(req, error_msg)
                return

        if req.return_sampling_mask and not self.spec_algorithm.is_none():
            error_msg = validate_spec_sampling_mask_request(req, self.spec_algorithm)
            if error_msg is not None:
                self._reject_sampling_mask_request(req, error_msg)
                return

        if req.return_sampling_mask and get_exec().kernel.sampling_backend == "ascend":
            # The ascend backend samples from logits directly and never builds the
            # top-k/top-p support, so it cannot produce a sampling mask.
            error_msg = (
                "return_sampling_mask is not supported with the ascend "
                "sampling backend."
            )
            self._reject_sampling_mask_request(req, error_msg)
            return

        # Handle multimodal inputs
        if recv_req.mm_inputs is not None:
            try:
                image_inputs = self._get_multimodal_inputs(recv_req.mm_inputs)
            except _MultimodalInputProcessingError as error:
                req.set_finish_with_abort(
                    str(error),
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    err_type="InternalServerError",
                )
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

            SessionController.adjust_mm_offsets(recv_req, req, image_inputs)

            # The following steps are already fast, execute locally on each rank.
            # Expand a single image token into multiple dummy tokens for receiving image embeddings.
            # The pad function is model-specific and can be None for some backends.
            if (
                not self._try_apply_padded_mm_input_ids(recv_req, req, image_inputs)
                and self.pad_input_ids_func
            ):
                req.origin_input_ids = duplicate_pad_mm_input_ids(
                    req.origin_input_ids, image_inputs, self.pad_input_ids_func
                )
            req.extend_image_inputs(image_inputs)
            # the request now owns cleanup, including rejection after padding
            mm_cleanup.pop_all()
            self._maybe_compute_mrope_positions(req)

            if len(req.origin_input_ids) >= self.max_req_input_len:
                req.set_finish_with_abort(
                    error_msg=(
                        "Multimodal prompt is too long after expanding multimodal tokens. "
                        f"After expanding {len(req.origin_input_ids_unpadded)=} => {len(req.origin_input_ids)} >= {self.max_req_input_len}."
                    )
                )
                self.init_req_max_new_tokens(req)
                self._add_request_to_queue(req)
                return

        # initialize before returning
        self.init_req_max_new_tokens(req)

        # Validate prompt length
        error_msg = validate_input_length(
            req,
            self.max_req_input_len,
            get_serving().allow_auto_truncate,
        )
        if error_msg:
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if not recv_req.return_logprob and recv_req.logprob_start_len != -1:
            # When return_logprob is False, logprob_start_len should be ignored
            recv_req.logprob_start_len = -1

        if recv_req.logprob_start_len == -1:
            if recv_req.return_logprob and recv_req.token_ids_logprob is None:
                # If logprob is required but neither token_ids_logprob nor logprob_start_len is
                # set, return the logprobs for output tokens by default
                req.logprob_start_len = len(req.origin_input_ids)
            elif req.is_prefill_only:
                # For prefill-only requests with logprob_start_len == -1, set logprob_start_len
                # beyond input sequence to skip input logprob computation entirely
                req.logprob_start_len = len(req.origin_input_ids)
            else:
                # If return_logprob is False, only the last token requires logprob computation
                req.logprob_start_len = -1
        else:
            req.logprob_start_len = recv_req.logprob_start_len

        if req.logprob_start_len > len(req.origin_input_ids):
            error_msg = f"{req.logprob_start_len=} is higher than the number of input tokens {len(req.origin_input_ids)=}. Please use a smaller logprob_start_len."
            req.logprob_start_len = -1
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if (
            get_device().mlx_enable_sampling
            and req.return_logprob
            and 0 <= req.logprob_start_len < len(req.origin_input_ids)
        ):
            # The MLX sampling path computes output logprobs only; the
            # prefill result carries no input_token_logprobs, so letting
            # this through would crash output processing.
            error_msg = (
                "Prompt input logprobs (logprob_start_len) are not supported "
                "on the MLX sampling path; omit logprob_start_len to get "
                "output logprobs."
            )
            req.logprob_start_len = -1
            req.set_finish_with_abort(error_msg)
            self._add_request_to_queue(req)
            return

        if recv_req.return_routed_experts:
            error_msg = None
            if recv_req.routed_experts_start_len < 0:
                error_msg = (
                    f"{recv_req.routed_experts_start_len=} is lower than 0. "
                    "Please use a non-negative routed_experts_start_len."
                )

            if recv_req.routed_experts_start_len > len(req.origin_input_ids):
                error_msg = (
                    f"{recv_req.routed_experts_start_len=} is higher than the "
                    f"number of input tokens {len(req.origin_input_ids)=}. Please "
                    f"use a smaller routed_experts_start_len."
                )

            if error_msg is not None:
                req.routed_experts_start_len = 0
                req.set_finish_with_abort(error_msg)
                self._add_request_to_queue(req)
                return

        if recv_req.truncate is not None or recv_req.jc_pin_on_finish is not None:
            # Joint checkpoint, after every other check on this request.
            error_msg = self._jc_intake(req, recv_req)
            if error_msg is not None:
                req.set_finish_with_abort(error_msg)
                self._add_request_to_queue(req)
                return

        if get_parallel().pp_rank == 0 and getattr(
            self.tree_cache.cache_controller, "pp_prefetch_command_group", None
        ):
            recv_req.pp_prefetch_ticketed = bool(self._prefetch_kvcache(req))
            self.tree_cache.bind_prefetch_ticket(req.rid, recv_req.pp_prefetch_ticketed)

        added_to_grammar_queue = self.grammar_manager.process_req_with_grammar(req)
        if not added_to_grammar_queue:
            self._add_request_to_queue(req)

    def handle_batch_generate_request(
        self,
        recv_req: BatchTokenizedGenerateReqInput,
    ):
        """Handle optimized batch generate request."""
        logger.debug(f"Processing batch generate request with {len(recv_req)} requests")

        # Process each request in the batch
        for tokenized_req in recv_req:
            self.handle_generate_request(tokenized_req)

    def _prefetch_kvcache(self, req: Req, storage_hit_end: Optional[int] = None):
        if self.enable_hicache_storage or self.enable_lmcache:
            req.init_next_round_input(self.tree_cache, cow_mamba=False)
            tree_cache = self.tree_cache
            buffer_mode = get_memory().hicache_host_memory_mode == "buffer_only"
            last_host_node = req.last_host_node
            # Buffer mode host-backups nothing, so match_prefix anchors at
            # root; re-anchor on the deepest device node. The anchor is only
            # read for hash/extra-key context here (never locked), so a device
            # node serves. Cache mode keeps the is_backuped gate below: its
            # write-through prefix is contiguous from root, so an unbacked
            # anchor means a guaranteed storage miss.
            if (
                buffer_mode
                and tree_cache.is_root(last_host_node)
                and not tree_cache.is_root(req.last_node)
            ):
                last_host_node = req.last_node

            matched_len = req.prefix_len + req.host_hit_length
            req.storage_prefetch_last_match_len = matched_len

            if (
                tree_cache.is_backuped(last_host_node)
                or tree_cache.is_root(last_host_node)
                or (
                    buffer_mode
                    and tree_cache.get_last_hash_value(last_host_node) is not None
                )
            ):
                match_end = req._compute_max_prefix_len(
                    len(req.full_untruncated_fill_ids)
                )
                new_input_tokens = req.full_untruncated_fill_ids[matched_len:match_end]
                prefix_keys = (
                    tree_cache.get_prefix_hash_values(last_host_node)
                    if tree_cache.hicache_storage_pass_prefix_keys
                    else None
                )
                return tree_cache.prefetch_from_storage(
                    req.cache_request_handle,
                    last_host_node,
                    new_input_tokens,
                    tree_cache.get_last_hash_value(last_host_node),
                    prefix_keys,
                    matched_prefix_tokens=req.full_untruncated_fill_ids[:matched_len],
                    extra_key=req.extra_key,
                    cache_salt=req.cache_salt,
                    storage_hit_end=storage_hit_end,
                )

    def _process_storage_prefetch_retries(self):
        """Issue due L3 attempts in the current waiting-queue order."""
        retries = self.tree_cache.storage_prefetch_retries
        if retries is None:
            return
        memory = get_memory()
        for req, storage_hit_end in retries.pop_ready(
            self.waiting_queue,
            memory.hicache_storage_prefetch_retry_poll_interval,
            memory.hicache_storage_prefetch_retry_max_attempts,
        ):
            self._retry_storage_prefetch(req, storage_hit_end)

    def _retry_storage_prefetch(
        self, req: Req, storage_hit_end: Optional[int] = None
    ) -> None:
        req.storage_prefetch_retry_attempts += 1
        max_attempts = get_memory().hicache_storage_prefetch_retry_max_attempts
        if req.storage_prefetch_retry_attempts >= max_attempts:
            logger.warning(
                "HiCache storage prefetch reissue cap reached req=%s attempts=%d; "
                "the request is admitted without further L3 lookups",
                req.rid,
                req.storage_prefetch_retry_attempts,
            )
        else:
            logger.debug(
                "HiCache storage prefetch re-issue req=%s attempt=%d",
                req.rid,
                req.storage_prefetch_retry_attempts,
            )
        self._prefetch_kvcache(req, storage_hit_end)

    def _prefetch_after_device_hit_loss(self, req: Req) -> bool:
        """Re-query an L3 range newly exposed by queue-time device eviction."""
        previous_match_len = req.storage_prefetch_last_match_len
        buffer_pipeline = self.tree_cache.buffer_pipeline
        if not previous_match_len or (
            buffer_pipeline is not None
            and buffer_pipeline.has_staged(req.cache_request_handle)
        ):
            return False
        current_match_len = req.prefix_len + req.host_hit_length
        if current_match_len >= previous_match_len:
            return False
        if (
            req.storage_prefetch_retry_attempts
            >= get_memory().hicache_storage_prefetch_retry_max_attempts
        ):
            # Past the re-issue cap the shorter live match is admitted as is.
            req.storage_prefetch_last_match_len = current_match_len
            return False
        logger.warning(
            "HiCache device prefix shrank before admission req=%s "
            "lookup_match=%d current_match=%d; reissuing storage lookup",
            req.rid,
            previous_match_len,
            current_match_len,
        )
        self._retry_storage_prefetch(req)
        return True

    def retire_unadmitted_request(self, req: Req) -> None:
        """Finish a request the disaggregation queues rejected at their door."""
        # `create_req` marks a streaming session in-flight, and the pre-abort
        # detach lives in `StreamingSession.find_active_slot`, which only runs
        # while scheduling; a session left in-flight rejects every later request.
        if req.session is not None and req.session.streaming:
            req.release_mm_inputs_on_abort()
            req.session.abort_req()
            req.session = None
        # `beam_coordinator.validate_and_init` counts the group in ahead of the
        # checks that reject; no-op when the request has no group.
        self.beam_coordinator.retire_group(req)
        # PREFILL runs `_prefetch_kvcache` before its door, so even the
        # one-token stub is registered with the cache by now:
        # `prefetch_from_storage` arms the paced-retry set for this attempt's
        # cache handle. Only a `finish`/ABORT and a `waiting_queue` sweep clear
        # that, and a retired request reaches neither.
        self._release_aborted_request(req)
        # `update_finish_state` returns early once `finished()`, so an already
        # set `finished_reason` is what the client receives; report the same.
        reason = req.finished_reason or req.to_finish
        req.time_stats.trace_ctx.abort(abort_info={"reason": reason.message})
        req.update_finish_state()
        self.output_streamer.stream_output([req], req.return_logprob)

    def _add_request_to_queue(self, req: Req, is_retracted: bool = False):
        if not self._set_or_validate_priority(req):
            self._release_aborted_request(req)
            return
        if is_retracted:
            req.storage_prefetch_retry_attempts = 0
            req.storage_prefetch_last_match_len = None
            req.staged_prefetch_plan = None
        if self.disaggregation_mode == DisaggregationMode.NULL:
            if self._abort_on_queued_limit(req):
                self._release_aborted_request(req)
                return
            if self.prefix_reload.takes(req):
                self.prefix_reload.submit(req)
                return
            self._prefetch_kvcache(req)
            self.waiting_queue.append(req)
            if not is_retracted:
                self.prefix_residency_trace.on_arrival(
                    req,
                    tree_cache=self.tree_cache,
                    free_tokens=self.token_to_kv_pool_allocator.available_size(),
                    num_running=len(self.running_batch.reqs),
                    num_waiting=len(self.waiting_queue) - 1,
                    chunk_in_progress=self.chunked_req is not None,
                )
            req.time_stats.set_wait_queue_entry_time()
            req.arrival_processed_tokens = self.processed_tokens_counter
        elif self.disaggregation_mode == DisaggregationMode.PREFILL:
            self._prefetch_kvcache(req)
            self.disagg_prefill_bootstrap_queue.add(
                req, self.model_config.num_key_value_heads
            )
            req.time_stats.set_prefill_bootstrap_queue_entry_time()
        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            self.disagg_decode_prealloc_queue.add(req, is_retracted=is_retracted)
            if not is_retracted:
                req.time_stats.set_decode_prealloc_queue_entry_time()
            else:
                # Restart the queue wait here;
                # resume_retracted_reqs() re-queues the request without stamping it.
                req.time_stats.set_wait_queue_entry_time()
        else:
            raise ValueError(f"Invalid {self.disaggregation_mode=}")

    def _reject_sampling_mask_request(self, req: Req, error_msg: str) -> None:
        """Return a sampling-mask validation error without running the model."""
        logger.error(f"{error_msg}, {req.rid=}")
        req.time_stats.trace_ctx.abort(abort_info={"reason": error_msg})
        prepare_abort(req, error_msg, status_code=HTTPStatus.BAD_REQUEST)
        self.output_streamer.stream_output([req], req.return_logprob)

    def _set_or_validate_priority(self, req: Req) -> bool:
        """Set the default priority value, or abort the request based on the priority scheduling mode."""
        if self.enable_priority_scheduling and req.priority is None:
            if self.schedule_low_priority_values_first:
                req.priority = sys.maxsize
            else:
                req.priority = -sys.maxsize - 1
        elif (
            not self.enable_priority_scheduling
            and req.priority is not None
            and self.abort_on_priority_when_disabled
        ):
            abort_req = _make_abort_req(
                req,
                finished_reason={
                    "type": "abort",
                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                    "message": "Using priority is disabled for this server. Please send a new request without a priority.",
                },
            )
            req.time_stats.trace_ctx.abort(abort_info=abort_req.finished_reason)
            self.send_abort_output(abort_req, req)
            return False
        return True

    def _release_aborted_request(self, req: Req) -> None:
        """Drop the cache-side state an aborted request left behind."""
        req.release_mm_inputs_on_abort()
        self.tree_cache.finish(req.cache_request_handle, CacheRequestOutcome.ABORT)
        if req.session is not None and req.session.streaming:
            req.session.abort_req()

    def _abort_on_queued_limit(self, recv_req: Req) -> bool:
        """Abort an incoming or existing request if the waiting queue is full. Returns True if the incoming request is aborted."""
        if (
            self.max_queued_requests is None
            or len(self.waiting_queue) + 1 <= self.max_queued_requests
        ):
            return False

        # Reject the incoming request by default.
        req_to_abort = recv_req
        message = "The request queue is full."
        if self.enable_priority_scheduling:
            # With priority scheduling, consider aboritng an existing request based on the priority.
            # direction = 1  => smaller number = higher priority; -1 => larger number = higher priority.
            # max(...) + (direction * priority, queue_time_start) picks the least-preferred request.
            # Tie: later queue_time_start (newer) is evicted first. Preempt only if strictly better.
            direction = 1 if self.schedule_low_priority_values_first else -1
            key_fn = lambda item: (
                direction * item[1].priority,
                item[1].time_stats.wait_queue_entry_time,
            )
            idx, candidate_req = max(enumerate(self.waiting_queue), key=key_fn)
            abort_existing_req = (
                direction * recv_req.priority < direction * candidate_req.priority
            )
            if abort_existing_req:
                self._release_aborted_request(candidate_req)
                self.waiting_queue.pop(idx)
                self.beam_coordinator.retire_group(candidate_req)
                req_to_abort = candidate_req
                message = "The request is aborted by a higher priority request."

        self.send_abort_output(
            _make_abort_req(
                req_to_abort,
                finished_reason={
                    "type": "abort",
                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                    "message": message,
                },
            ),
            req_to_abort,
        )
        req_to_abort.time_stats.trace_ctx.abort(abort_info={"reason": message})
        return req_to_abort.rid == recv_req.rid

    def _poll_timeout_aborts(self) -> List[AbortReq]:
        """Emit aborts only; every rank must drop the same requests in the
        same iteration, or the extend-vs-decode decision splits and the
        collectives hang.
        """
        aborts: List[AbortReq] = []

        if (timeout_s := envs.SGLANG_REQ_WAITING_TIMEOUT.get()) > 0:
            deadline = time.perf_counter() - timeout_s
            for req in self.waiting_queue:
                entry_time = req.time_stats.wait_queue_entry_time
                if 0 < entry_time < deadline:
                    aborts.append(
                        AbortReq(
                            rid=req.rid,
                            abort_message="Request waiting timeout reached.",
                            finished_reason={
                                "type": "abort",
                                "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                "message": "Request waiting timeout reached.",
                            },
                        )
                    )

        if (timeout_s := envs.SGLANG_REQ_RUNNING_TIMEOUT.get()) > 0:
            deadline = time.perf_counter() - timeout_s
            inflight_batches = self._collect_inflight_batches()
            seen_rids = set()
            for batch in inflight_batches:
                if batch is None:
                    continue
                for req in batch.reqs:
                    # Polling must not re-emit an abort awaiting result processing.
                    if (
                        req.rid in seen_rids
                        or req.finished()
                        or req.to_finish is not None
                    ):
                        continue
                    seen_rids.add(req.rid)
                    if 0 < req.time_stats.forward_entry_time < deadline:
                        aborts.append(
                            AbortReq(
                                rid=req.rid,
                                abort_message="Request running timeout reached.",
                                finished_reason={
                                    "type": "abort",
                                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                                    "message": "Request running timeout reached.",
                                },
                            )
                        )

        return aborts

    def handle_embedding_request(
        self,
        recv_req: TokenizedEmbeddingReqInput,
        *,
        mm_input_error: Optional[str] = None,
    ):
        with ExitStack() as mm_cleanup:
            if isinstance(
                recv_req.mm_inputs, (MultimodalInputs, MultimodalProcessorOutput)
            ):
                for item in recv_req.mm_inputs.mm_items:
                    mm_cleanup.callback(item.release_transport_proxies)
            self._handle_embedding_request(
                recv_req, mm_cleanup, mm_input_error=mm_input_error
            )

    def _handle_embedding_request(
        self,
        recv_req: TokenizedEmbeddingReqInput,
        mm_cleanup: ExitStack,
        *,
        mm_input_error: Optional[str] = None,
    ):
        req = Req(
            recv_req.rid,
            recv_req.input_text,
            recv_req.input_ids,
            recv_req.sampling_params,
            positional_embed_overrides=recv_req.positional_embed_overrides,
            token_type_ids=recv_req.token_type_ids,
            routed_dp_rank=recv_req.routed_dp_rank,
            priority=recv_req.priority,
            dimensions=recv_req.dimensions,
            lora_id=recv_req.lora_id,
            http_worker_ipc=recv_req.http_worker_ipc,
            time_stats=recv_req.time_stats,
            return_pooled_hidden_states=recv_req.return_pooled_hidden_states,
            multi_item_delimiter_indices=recv_req.multi_item_delimiter_indices,
            token_indices_to_pool=recv_req.token_indices_to_pool,
            decision_layout=recv_req.decision_layout,
        )
        req.tokenizer = self.tokenizer
        self._maybe_namespace_elastic_radix_cache(req)
        self._record_kv_event_lora_name(req, recv_req.lora_name)

        if mm_input_error is not None:
            req.set_finish_with_abort(
                mm_input_error,
                status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                err_type="InternalServerError",
            )
            self._add_request_to_queue(req)
            return

        # Handle multimodal inputs
        if recv_req.mm_inputs is not None:
            try:
                image_inputs = self._get_multimodal_inputs(recv_req.mm_inputs)
            except _MultimodalInputProcessingError as error:
                req.set_finish_with_abort(
                    str(error),
                    status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
                    err_type="InternalServerError",
                )
                self._add_request_to_queue(req)
                return
            # Expand a single image token into multiple dummy tokens for receiving image embeddings
            # The `pad_input_ids_func` is model-specific and may be None for
            # embedding models or models not requiring special padding.
            # If None, `req.origin_input_ids` is expected to be correctly populated already.
            if (
                not self._try_apply_padded_mm_input_ids(recv_req, req, image_inputs)
                and self.pad_input_ids_func
            ):
                req.origin_input_ids = duplicate_pad_mm_input_ids(
                    req.origin_input_ids, image_inputs, self.pad_input_ids_func
                )

            req.extend_image_inputs(image_inputs)
            mm_cleanup.pop_all()
            self._maybe_compute_mrope_positions(req)

            if len(req.origin_input_ids) >= self.max_req_input_len:
                req.set_finish_with_abort(
                    error_msg=(
                        "Multimodal prompt is too long after expanding multimodal tokens. "
                        f"After expanding {len(req.origin_input_ids_unpadded)=} => {len(req.origin_input_ids)} >= {self.max_req_input_len}."
                    )
                )
                self._add_request_to_queue(req)
                return

        # Validate prompts length
        error_msg = validate_input_length(
            req,
            self.max_req_input_len,
            get_serving().allow_auto_truncate,
        )
        if error_msg:
            self._add_request_to_queue(req)
            return

        # Copy more attributes
        req.logprob_start_len = -1
        self._add_request_to_queue(req)

    def handle_batch_embedding_request(
        self,
        recv_req: BatchTokenizedEmbeddingReqInput,
    ):
        """Handle optimized batch embedding request."""
        logger.debug(
            f"Processing batch embedding request with {len(recv_req)} requests"
        )

        # Process each request in the batch
        for tokenized_req in recv_req:
            self.handle_embedding_request(tokenized_req)

    def stash_chunked_request(self, req: Req):
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.checkpoint_disagg_prefill(req)
        else:
            checkpoint_kv_cache(req, self.tree_cache)

    def process_pending_chunked_abort(self) -> None:
        """Abort an in-flight chunked-prefill request once it is safe to do so.

        ``abort_request`` only records the target in ``_pending_chunked_abort_req``
        (tearing it down mid-iteration is unsafe). Clearing ``chunked_req`` here at
        the top of the scheduling step stops the next chunk from launching; the
        chunk already launched is drained when its result is resolved. Under overlap
        the result lands a step later, so the batch-result processors keep
        ``inflight_middle_chunks`` accounting intact and skip the aborted chunk:
        ``process_batch_result_disagg_prefill`` via its ``is_aborted`` drop, and
        ``process_batch_result_prefill`` via its chunked branch (the finished req
        is excluded from streaming and its logprob offset is still accounted).
        Mirrors ``handle_bootstrap_failure``.
        """
        req = self._pending_chunked_abort_req
        if req is None:
            return
        if self.chunked_req is not req:
            # Already past chunked prefill; the running-batch abort path handles
            # it. Drop the marker once the request is actually gone.
            if req.finished() or not req.kv.holds_kv:
                self._pending_chunked_abort_req = None
                return
            # The request moved to another scheduler queue after abort_request
            # deferred it, so retry against its current location.
            self._pending_chunked_abort_req = None
            self.abort_request(AbortReq(rid=req.rid))
            return

        reason = req.discard_output_reason or FINISH_ABORT("Aborted")
        prepare_abort(req, reason.message, reason.status_code)
        req.time_stats.trace_ctx.abort(abort_info={"reason": reason.message})
        req.to_finish = None
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            self.clear_pending_chunk_send(req)
            req.disagg_kv_sender.abort()
            maybe_release_metadata_buffer(
                req, self.req_to_metadata_buffer_idx_allocator
            )
            req.pending_bootstrap = False
        self._release_aborted_request(req)
        release_kv_cache(req, self.tree_cache, checkpoint=False)

        self.chunked_req = None
        self._pending_chunked_abort_req = None
        # A client abort leaves the message to the tokenizer.
        finished_reason = req.discard_output_reason and reason.to_json()
        self.send_abort_output(
            _make_abort_req(req, finished_reason=finished_reason), req
        )
        logger.debug(f"Abort chunked prefill request. {req.rid=}")

    def _build_hisparse_decode_batch(self, reqs):
        """Build a ScheduleBatch for hisparse requests transitioning from staging to decode."""
        device = self.device

        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            model_config=self.model_config,
            enable_overlap=self.enable_overlap,
            spec_algorithm=self.spec_algorithm,
        )

        req_pool_indices = [r.kv.req_pool_idx for r in reqs]
        batch.req_pool_indices = torch.tensor(
            req_pool_indices, dtype=torch.int64, device=device
        )
        batch.req_pool_indices_cpu = torch.tensor(req_pool_indices, dtype=torch.int64)
        seq_lens = [len(r.origin_input_ids) + len(r.output_ids) - 1 for r in reqs]
        batch.seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device=device)
        batch.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        batch.orig_seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        batch.seq_lens_sum = sum(seq_lens)
        # Stash last token into relay; resolve_forward_inputs will gather.
        last_tokens = torch.tensor(
            [r.output_ids[-1] for r in reqs], dtype=torch.int64, device=device
        )
        self.future_map.stash(
            batch.req_pool_indices, RelayPayload(bonus_tokens=last_tokens)
        )
        batch.input_ids = None

        if not batch.spec_algorithm.is_none():
            batch.spec_info = self.future_map.make_staged_spec_input(
                batch.req_pool_indices
            )

        if batch.return_logprob:
            batch.top_logprobs_nums = [r.logprob.top_logprobs_num for r in reqs]
            batch.token_ids_logprobs = [list(r.origin_input_ids) for r in reqs]

        batch.sampling_info = SamplingBatchInfo.from_schedule_batch(
            batch, self.model_config.vocab_size
        )
        # todo hisparse, maybe other info to contain for the new batch
        return batch

    def _process_hicache_events(
        self, should_retry_storage_prefetch: bool = True
    ) -> None:
        # The HiCache drain is TP-wide consensus; run it before rank-local
        # decisions (_should_defer_prefill) or ranks enter different collectives.
        if (
            self.enable_hierarchical_cache
            or get_memory().enable_flexkv
            or self.enable_unified_cache_external_linker
            or self.enable_lmcache
        ):
            self.tree_cache.check_hicache_events()
            if self.enable_hicache_storage and should_retry_storage_prefetch:
                self._process_storage_prefetch_retries()

    def _serve_prefix_reloads(self):
        """Load reload_only requests' prefixes back between two batches and answer them."""
        if not self.prefix_reload.has_pending():
            return
        in_flight = self.running_batch.reqs + (
            [self.chunked_req] if self.chunked_req is not None else []
        )
        answered = self.prefix_reload.run_pending(
            running_reqs=in_flight,
            new_token_ratio=self.new_token_ratio_tracker.current,
        )
        if answered:
            self.output_streamer.stream_output(answered, False)

    @scheduler_stage_method(SCHEDULER_STAGE_GET_NEXT_BATCH)
    def get_next_batch_to_run(
        self, running_batch: ScheduleBatch, last_batch: Optional[ScheduleBatch]
    ) -> NextBatchPlan:
        self.process_pending_chunked_abort()
        self._process_hicache_events()
        self._apply_request_deadlines()
        self.prefix_residency_trace.on_step()
        self.prefix_linger.release_expired()
        self._serve_prefix_reloads()

        if self.dllm_config is not None:
            self.dllm_manager.filter_finished_reqs()

        # Merge the prefill batch into the running batch
        reqs_to_exclude = set()

        if self.dllm_config is not None and self.dllm_manager.any_staging_reqs():
            reqs_to_exclude.update(self.dllm_manager.staging_queue)
            for req in self.dllm_manager.staging_queue:
                self.finish_dllm_forward(req)

        if self.chunked_req is not None:
            # Move the chunked request out of the batch so that we can merge
            # only finished requests to running_batch.
            reqs_to_exclude.add(self.chunked_req)

            # A parked chunk (add_chunked_req hybrid-SWA early-return) leaves
            # extend_end at prefix_len: it computed no new KV, so nothing to stash.
            if self.chunked_req.extend_end > self.chunked_req.prefix_len:
                self.stash_chunked_request(self.chunked_req)

        # HiSparse has its own prefill-to-decode transition; skip last_batch merge.
        if self.enable_hisparse:
            ready_reqs = self.hisparse_coordinator.collect_ready_reqs()
            if len(ready_reqs) > 0:
                new_batch = self._build_hisparse_decode_batch(ready_reqs)
                if running_batch.is_empty():
                    running_batch = new_batch
                else:
                    running_batch.merge_batch(new_batch)
                running_batch.hisparse_coordinator = self.hisparse_coordinator
            # Reset batch_is_full so the scheduler can schedule more prefills.
            running_batch.batch_is_full = False

        if (
            not self.enable_hisparse
            and last_batch
            and last_batch.forward_mode.is_extend()
        ):
            if last_batch.chunked_req is not None:
                # In the context pipeline parallelism, after the last chunk, the current microbatch still track outdated chunked_req.
                # We need to discard it.
                reqs_to_exclude.add(last_batch.chunked_req)

            if self.dllm_config is not None and last_batch.reqs:
                reqs_to_exclude.update(last_batch.reqs)

            # Filter batch
            last_bs = last_batch.batch_size()
            last_batch.filter_batch(reqs_to_exclude=list(reqs_to_exclude))
            if last_batch.batch_size() < last_bs:
                running_batch.batch_is_full = False

            # Merge the new batch into the running batch. A running batch that
            # DP attention converted to extend is last_batch itself: filtered
            # in place above, nothing to merge.
            if not last_batch.is_empty() and last_batch is not running_batch:
                if running_batch.is_empty():
                    running_batch = last_batch
                else:
                    # Merge running_batch with prefill batch
                    running_batch.merge_batch(last_batch)

        # Every step, not only after a merge: overlap merges a prefill's requests
        # before its result finishes them, and update_running_batch may never run.
        running_bs = running_batch.batch_size()
        running_batch.filter_batch()
        if running_batch.batch_size() < running_bs:
            running_batch.batch_is_full = False

        if self.enable_joint_checkpoint:
            running_batch = self._jc_on_step(running_batch)

        if self.dllm_config is not None:
            new_batch = self.get_new_batch_dllm(running_batch)
        elif self._should_defer_prefill(running_batch) or self._priority_defers_prefill(
            running_batch
        ):
            new_batch = None
        else:
            prefill_plan = self.get_new_batch_prefill(running_batch)
            new_batch = prefill_plan.batch_to_run
            running_batch = prefill_plan.running_batch

        need_mlp_sync = self.require_mlp_sync
        if (
            need_mlp_sync
            and not self.spec_algorithm.is_none()
            and not envs.SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION.get()
        ):
            # NOTE: This branch makes sure prefill and decode batches will not be mixed when spec and dp-attn is enabled.
            # Before merging the new batch into running batch:
            # 1. All new batches are none -> need_mlp_sync remains true (sync is needed for decode batch).
            # 2. All new batches are some (prefill / idle) -> we do not need prepare mlp sync one more time.
            new_batch = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(new_batch)
            need_mlp_sync = new_batch is None

        if new_batch is not None:
            # Run prefill first if possible
            ret = new_batch
        else:
            # Run decode (skip for prefill-only batches)
            if not running_batch.is_empty() and not running_batch.is_prefill_only:
                decode_batch = self.update_running_batch(running_batch)
                ret = (
                    decode_batch
                    if decode_batch is not None and not decode_batch.is_empty()
                    else None
                )
            else:
                ret = None

        # Handle DP attention and log stats
        ret = self.dp_attn_adapter.maybe_prepare_mlp_sync_batch(
            ret, need_sync=need_mlp_sync
        )
        # Decode->extend conversion keeps a heterogeneous dp step replayable.
        # A converted running batch stays the running batch; next step it comes
        # back as last_batch and is filtered in place, not merged with itself.
        ret = self.dp_attn_adapter.maybe_convert_decode_to_extend(ret)
        self._arm_prefill_decode_interval(ret)

        # Handle ngram embedding
        ret = self.ngram_embedding_manager.prepare_for_forward(
            ret, chunked_req=self.chunked_req
        )

        if ret:
            set_schedule_time_batch(ret)

        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def get_num_allocatable_reqs(
        self,
        running_bs: int,
        beam_width: Optional[int] = None,
        running_batch: Optional[ScheduleBatch] = None,
        num_held_rows: int = 0,
    ) -> int:
        pp_budget = get_parallel().pp_max_micro_batch_size - running_bs
        # Rows the counted requests may occupy: the free rows, plus the rows that
        # counted requests already hold (a continuing chunk, a session borrow),
        # minus the rows promised to beam members.
        active_batch = running_batch or self.running_batch
        row_budget = max(
            self.req_to_token_pool.available_size()
            + num_held_rows
            - self.beam_coordinator.pending_member_rows(active_batch),
            0,
        )
        res = min(pp_budget, row_budget)
        if beam_width is not None:
            # A beam candidate owns beam_width rows once decoding.
            res = min(res, row_budget // beam_width)

        return res

    def get_new_batch_prefill(self, running_batch: ScheduleBatch) -> NextBatchPlan:
        prefill_delayer_single_pass = None
        if self.prefill_delayer:
            # Get max usage across all pools for prefill delay decision
            max_pool_usage = (
                self.pool_stats_observer.get_pool_stats().get_max_pool_usage()
            )
            prefill_delayer_single_pass = PrefillDelayerSinglePassExecutor(
                self.prefill_delayer, token_usage=max_pool_usage
            )

        ret, running_batch = self._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=prefill_delayer_single_pass,
            running_batch=running_batch,
        )

        if self.prefill_delayer:
            observed_prefill_bs = prefill_delayer_single_pass.finalize(
                actual_prefill_bs=ret.batch_size() if ret is not None else 0
            )
            if observed_prefill_bs > 0:
                self.max_prefill_bs = self.prefill_bs_tracker.observe_attempt(
                    observed_prefill_bs
                )

        return NextBatchPlan(batch_to_run=ret, running_batch=running_batch)

    def _get_new_batch_prefill_raw(
        self,
        prefill_delayer_single_pass: Optional[PrefillDelayerSinglePassExecutor],
        running_batch: ScheduleBatch,
    ) -> Tuple[Optional[ScheduleBatch], ScheduleBatch]:
        # Check if the grammar is ready in the grammar queue
        if self.grammar_manager.has_waiting_grammars():
            ready_grammar_requests = self.grammar_manager.get_ready_grammar_requests()
            for req in ready_grammar_requests:
                self._add_request_to_queue(req)

        if self.enable_priority_preemption or self.is_hybrid_swa:
            # Reset batch_is_full to try preemption with a prefill adder.
            running_batch.batch_is_full = False
        if running_batch.is_empty():
            # An empty batch has no request left to leave, and only a leaving
            # request clears the flag elsewhere, so admission would stay shut.
            running_batch.batch_is_full = False

        if (
            running_batch.batch_is_full or len(self.waiting_queue) == 0
        ) and self.chunked_req is None:
            return None, running_batch

        running_bs = len(running_batch.reqs)
        # Skipped during a chunked prefill: that pass must proceed regardless.
        if (
            self.min_free_slots_delayer is not None
            and self.chunked_req is None
            and self.min_free_slots_delayer.should_delay(
                running_bs=running_bs,
                num_allocatable_reqs=self.get_num_allocatable_reqs(
                    running_bs, running_batch=running_batch
                ),
            )
        ):
            return None, running_batch

        # A chunked request skips this check: it keeps its req_to_token row across
        # chunks, and under PP it (or a dllm request) may finish in another
        # microbatch, so holding it back here would leak its memory.
        if (
            self.get_num_allocatable_reqs(running_bs, running_batch=running_batch) <= 0
            and self.chunked_req is None
            and not self.enable_priority_preemption
        ):
            running_batch.batch_is_full = True
            return None, running_batch

        # Get priority queue
        self.policy.calc_priority(
            self.waiting_queue,
            running_batch,
            processed_tokens=self.processed_tokens_counter,
        )
        # Joint checkpoint P3: the truncate successors admitted alone this step.
        jc_exclusive: Optional[List[Req]] = None
        if self.enable_joint_checkpoint:
            self._jc_front_waiting_queue()
            jc_exclusive = self._jc_admit_first_exclusive(running_batch)
        # Requests that outrank the chunked request, admitted without it this step.
        priority_exclusive: Optional[List[Req]] = None
        if jc_exclusive is None and self.priority_preempt_chunked_prefill:
            priority_exclusive = self._priority_chunk_yield_reqs(running_batch)
        exclusive = jc_exclusive if jc_exclusive is not None else priority_exclusive

        if TEST_RETRACT and running_bs > TEST_RETRACT_NO_PREFILL_BS:
            # If we are testing retraction and the running batch size exceeds
            # TEST_RETRACT_NO_PREFILL_BS, we skip the prefill to keep the requests
            # in the waiting queue.
            return None, running_batch

        # Determine chunked_prefill_size for this batch
        chunked_prefill_size = self.chunked_prefill_size
        if self.chunked_req is not None and self.dynamic_chunk_sizer is not None:
            history_len = self.chunked_req.prefix_len
            dynamic_size = self.dynamic_chunk_sizer.predict(history_len)
            if dynamic_size is not None:
                chunked_prefill_size = dynamic_size
        if exclusive is not None:
            # Whole requests only (each fits the small exclusive-step budget):
            # without a chunk size none of them can become a second chunked_req.
            chunked_prefill_size = None

        # Prefill policy
        # Get BLOCK_M from the backend for tile-budget admission logic
        attn_backend = self.tp_worker.model_runner.attn_backend
        if hasattr(attn_backend, "extend_attention_block_m"):
            prefill_tile_block_m = attn_backend.extend_attention_block_m
        else:
            prefill_tile_block_m = 64  # Fallback for non-Triton backends

        adder = self.get_prefill_adder_class()(
            self.page_size,
            self.tree_cache,
            self.token_to_kv_pool_allocator,
            running_batch,
            self.new_token_ratio_tracker.current,
            self.max_prefill_tokens,
            chunked_prefill_size,
            running_bs if self.is_mixed_chunk else 0,
            self.priority_scheduling_preemption_threshold,
            max_prefill_bs=int(self.max_prefill_bs),
            max_running_requests=self.max_running_requests,
            prefill_max_requests=get_schedule().prefill_max_requests,
            prefill_delayer_single_pass=prefill_delayer_single_pass,
            dllm_config=self.dllm_config,
            waiting_queue_len=len(self.waiting_queue),
            prefill_tile_block_m=prefill_tile_block_m,
            load_back_deferral=self.prefix_reload.deferral,
        )

        # The chunked request sits out an exclusive step (_jc_admit_first_exclusive,
        # _priority_chunk_yield_reqs) and a round whose pool cannot hold its next
        # chunk (_jc_chunk_must_wait).
        chunk_sits_out = exclusive is not None or self._jc_chunk_must_wait(
            adder, running_batch
        )
        # The tail keeps its room in a round the chunk sits out: its admission
        # counted the whole request, and decode cannot grow into an overcommitted pool.
        if chunk_sits_out and self.chunked_req is not None:
            adder.memory_budget.total_offset += self._jc_chunked_req_remaining_tokens(
                adder, start=self.chunked_req.prefix_len
            )

        if self.chunked_req is not None and not chunk_sits_out:
            self.chunked_req.init_next_round_input()
            adder.chunked_req_limit = self.policy.shortest_prefill_chunk_limit(
                self.chunked_req,
                self.waiting_queue,
                adder.rem_chunk_tokens or 0,
                self.page_size,
            )
            self.chunked_req = adder.add_chunked_req(self.chunked_req)
            if self.chunked_req is not None and self.enable_joint_checkpoint:
                # Its admission budgeted only this chunk; the valve must not
                # admit another request into the room its tail still needs.
                adder.memory_budget.total_offset += (
                    self._jc_chunked_req_remaining_tokens(
                        adder, start=self.chunked_req.extend_end
                    )
                )

        if self.enable_lora:
            running_loras = {
                req.lora_id for req in running_batch.reqs if not req.finished()
            }
            # Account for LoRAs that are already loaded in the adder, such as chunked requests
            running_loras.update(req.lora_id for req in adder.can_run_list)

            if self.lora_drainer:
                self.lora_drainer.update_draining_state(
                    self.waiting_queue,
                    running_batch.reqs,
                )

        mamba_allocator = getattr(self.req_to_token_pool, "mamba_allocator", None)
        if mamba_allocator is not None:
            mamba_allocator.alloc_group_begin(len(self.waiting_queue))
        buffer_pipeline = self.tree_cache.buffer_pipeline
        deadline_held = False
        # Get requests from the waiting queue to a new prefill batch
        for req in self.waiting_queue if exclusive is None else exclusive:
            # A spent pass budget admits no one, even before the first
            # candidate: the resumed chunk or mixed decode rows can spend it.
            if adder.budget_state() == AddReqResult.OTHER:
                self.prefix_residency_trace.on_passed_over(req, reason="BUDGET")
                break
            if self.enable_lora and not self.can_schedule_lora_req(req, running_loras):
                continue
            if self._deadline_holds(req, running_batch, adder.can_run_list):
                deadline_held = True
                self.prefix_residency_trace.on_passed_over(req, reason="DEADLINE")
                continue

            # A forward batch runs one pooling mode, so setwise readout requests
            # (token_indices_to_pool) cannot share a batch with last-token ones.
            # Admit only the first request's mode; the other stays queued.
            if adder.can_run_list and (
                (req.token_indices_to_pool is not None)
                != (adder.can_run_list[0].token_indices_to_pool is not None)
            ):
                continue

            running_bs = len(running_batch.reqs)
            candidate_beam_width = (
                req.beam_group.beam_width if req.beam_group is not None else None
            )
            num_held_rows = sum(r.kv.holds_kv for r in adder.can_run_list)
            if len(adder.can_run_list) >= self.get_num_allocatable_reqs(
                running_bs,
                candidate_beam_width,
                running_batch=running_batch,
                num_held_rows=num_held_rows,
            ):
                running_batch.batch_is_full = True

            if running_batch.batch_is_full:
                if not self.enable_priority_preemption or not adder.preempt_to_schedule(
                    req
                ):
                    self.prefix_residency_trace.on_passed_over(req, reason="BATCH_FULL")
                    break

            if self.enable_hicache_storage or self.enable_lmcache:
                prefetch_done = self.tree_cache.check_prefetch_progress(
                    req.cache_request_handle
                )
                req.time_stats.observe_storage_prefetch_ready(prefetch_done)
                if not prefetch_done:
                    # skip staging requests that are ongoing prefetch
                    continue
                # Pop the L3-loaded span. Unified cache exposes its absolute
                # start so cache-mode L2/L3 attribution survives L3-tail eviction.
                loaded_tokens, loaded_start = self.tree_cache.pop_prefetch_loaded_span(
                    req.cache_request_handle
                )
                if loaded_tokens > 0:
                    req.storage_hit_length = loaded_tokens
                    req.storage_hit_start = loaded_start
                    # Cache-mode host memory is a resident L2 tier. Buffer mode
                    # marks the staged span below once it is surfaced.
                    req.host_hit_is_storage = False

            req.init_next_round_input(self.tree_cache)
            if self.prefix_reload.waits_for_copy(req):
                self.prefix_residency_trace.on_passed_over(req, reason="RELOAD")
                continue
            if self.priority_reserve.holds(
                req,
                remaining_tokens=adder.rem_total_tokens,
                engine_idle=running_batch.is_empty() and not adder.can_run_list,
            ):
                self.prefix_residency_trace.on_passed_over(req, reason="RESERVE")
                continue
            if self.enable_hicache_storage and (
                self._prefetch_after_device_hit_loss(req)
            ):
                continue
            if self.enable_hicache_storage and buffer_pipeline is not None:
                staging_ready = buffer_pipeline.prepare_staged_prefetch(req)
                req.time_stats.observe_storage_staging_ready(staging_ready)
                if not staging_ready:
                    continue
            if jc_exclusive is not None and not self._jc_exclusive_admits(
                req, adder.can_run_list
            ):
                res = AddReqResult.OTHER
            elif priority_exclusive is not None and not self._priority_yield_admits(
                req, adder.can_run_list
            ):
                res = AddReqResult.OTHER
            else:
                res = adder.add_one_req(
                    req,
                    has_chunked_req=(self.chunked_req is not None),
                    truncation_align_size=self.truncation_align_size,
                )
                if (
                    res == AddReqResult.NO_TOKEN
                    and self.enable_joint_checkpoint
                    and self.pin_table
                    and not (adder.can_run_list and adder.can_run_list[-1] is req)
                ):
                    # Pins give way to a request that has arrived.
                    res = self._jc_admit_under_memory_pressure(adder, req)

            if self.enable_lora:
                running_loras.add(req.lora_id)

            if res != AddReqResult.CONTINUE:
                if res == AddReqResult.NO_TOKEN:
                    # Set batch_is_full after making sure there are requests that can be served
                    running_batch.batch_is_full = len(adder.can_run_list) > 0 or (
                        not running_batch.is_empty()
                    )
                # revert matched mamba idx to avoid memory leak, if req is not added.
                # Only free if the slot was freshly allocated in this batch (not
                # pre-existing from a session). Session-held slots have their own
                # lifecycle and freeing them here causes double-free.
                added = len(adder.can_run_list) > 0 and req is adder.can_run_list[-1]
                if not added:
                    self.prefix_residency_trace.on_passed_over(req, reason=res.name)
                    # init_next_round_input() may stage deferred Mamba COW/clear
                    # metadata before add_one_req() rejects the request.
                    req.kv.mamba_cow_src_index = None
                    req.kv.mamba_needs_clear = False
                    if req.kv.holds_mamba and not getattr(req, "session", None):
                        self.tree_cache.req_to_token_pool.mamba_allocator.free(
                            req.kv.mamba_pool_idx.unsqueeze(-1)
                        )
                        req.kv.mamba_pool_idx = None
                break

        if mamba_allocator is not None:
            mamba_allocator.alloc_group_end()
        self._log_deadline_holds(deadline_held)
        self.prefix_reload.start_deferred(adder.deferred_load_backs)

        # Update waiting queue
        can_run_list: List[Req] = adder.can_run_list
        if len(can_run_list) == 0:
            self._priority_chunk_yield_blocked = priority_exclusive is not None
            # Preemption already released these requests; requeue them even
            # though the request they made room for was not admitted.
            for req in adder.preempt_list:
                self._add_request_to_queue(req)
            return None, running_batch

        can_run_set = set(can_run_list)
        for req in can_run_list:
            self.prefix_residency_trace.on_admitted(req)
        retries = self.tree_cache.storage_prefetch_retries
        if self.enable_hicache_storage and retries is not None:
            for req in can_run_list:
                retries.cancel(req.rid)
        self.waiting_queue = [x for x in self.waiting_queue if x not in can_run_set]
        if self.enable_joint_checkpoint:
            # Admitted truncate successors hold their prefix with their own
            # lock now (PrefillAdder took it); drop the truncate hold.
            for req in can_run_list:
                if req.jc_truncate_pos is not None:
                    self._jc_release_truncate_hold(req, "admitted")
        if adder.preempt_list:
            for req in adder.preempt_list:
                self._add_request_to_queue(req)

        if adder.new_chunked_req is not None:
            # Update chunked prefill
            assert self.chunked_req is None
            self.chunked_req = adder.new_chunked_req

        # The chunked request is not in a batch it sits out.
        batch_chunked_req = None if chunk_sits_out else self.chunked_req
        if batch_chunked_req is not None:
            batch_chunked_req.inflight_middle_chunks += 1

        set_time_batch(can_run_list, "set_forward_entry_time")

        # Create a new batch
        new_batch = ScheduleBatch.init_new(
            can_run_list,
            self.req_to_token_pool,
            self.token_to_kv_pool_allocator,
            self.tree_cache,
            self.model_config,
            self.enable_overlap,
            self.spec_algorithm,
            chunked_req=batch_chunked_req,
        )

        new_batch.contains_last_prefill_chunk = (
            batch_chunked_req is None or len(can_run_list) != 1
        )
        new_batch.hisparse_coordinator = self.hisparse_coordinator

        if self.enable_hierarchical_cache or self.enable_unified_cache_external_linker:
            # todo (zhiqiang): disable cuda graph execution if hicache loading triggered
            new_batch.hicache_consumer_index = (
                self.tree_cache.ready_to_load_host_cache()
            )

        new_batch.prepare_for_extend()

        if self.tp_worker.model_runner.prefill_aware_swa:
            for req in can_run_list:
                req.kv.swa_evict_floor = req.extend_end

        # Record prefill stats for logging after forward.
        new_batch.prefill_stats = PrefillStats.from_adder(
            adder,
            running_batch.reqs,
            self.enable_priority_scheduling,
            num_pending_tokens=self.load_inquirer._get_num_pending_tokens(
                chunk_deduct=(
                    self.chunked_req.extend_len if self.chunked_req is not None else 0
                ),
            ),
        )

        # Mixed-style chunked prefill
        if (
            self.is_mixed_chunk
            and not running_batch.is_empty()
            and not (new_batch.return_logprob or running_batch.return_logprob)
            # mix_with_running cats input_ids but not input_embeds — shapes would mismatch
            and new_batch.input_embeds is None
            # Beam member rows are not supported inside a mixed extend batch.
            and all(r.beam_group is None for r in running_batch.reqs)
        ):
            # TODO (lianmin): support return_logprob + mixed chunked prefill
            finishing_reqs = self._reqs_finishing_inflight(running_batch)
            running_batch.filter_batch(reqs_to_exclude=finishing_reqs)
            if finishing_reqs:
                running_batch.batch_is_full = False
            # The prefill admitted above may leave no KV room for the decode
            # rows. They then sit out this step and decode on the next decode
            # step, which fits them; a mixed step does not retract them.
            if not running_batch.is_empty() and running_batch.check_decode_mem():
                running_batch.prepare_for_decode()
                new_batch.mix_with_running(running_batch)
                new_batch.decoding_reqs = running_batch.reqs
                if not self.enable_overlap and not self.spec_algorithm.is_none():
                    # Non-overlap spec never writes the relay; stash the
                    # tails' pending tokens for the mixed input resolve.
                    last_tokens = torch.tensor(
                        [r.output_ids[-1] for r in running_batch.reqs],
                        dtype=torch.int64,
                        device=self.device,
                    )
                    self.future_map.stash_bonus_tokens(
                        running_batch.req_pool_indices, last_tokens
                    )
                running_batch = ScheduleBatch(
                    reqs=[], batch_is_full=running_batch.batch_is_full
                )
        else:
            new_batch.decoding_reqs = None

        return new_batch, running_batch

    def can_schedule_lora_req(
        self, req: Req, running_loras: set[Optional[str]]
    ) -> bool:
        """
        Check if a LoRA request can be scheduled.

        This method checks two conditions:
        1. The drainer allows scheduling (based on draining state)
        2. The LoRA adapter can be loaded (either already running or can be added)
        """
        if self.lora_drainer and not self.lora_drainer.can_schedule(req):
            return False

        if req.lora_id in running_loras:
            return True

        if self.enable_lora_overlap_loading:
            # For overlapping loading of LoRA weights with computation, we will load each
            # adapter one at a time, as opposed to loading them in one batch
            return self.lora_overlap_loader.try_overlap_load_lora(
                req.lora_id, running_loras
            )
        else:
            new_lora_set = {req.lora_id} | running_loras
            return self.tp_worker.model_runner.lora_manager.validate_lora_batch(
                new_lora_set
            )

    def _reqs_finishing_inflight(self, batch: ScheduleBatch) -> List[Req]:
        """Requests whose queued result commits their last output by length."""
        if not self.enable_skip_finishing_decode or not self.result_queue:
            return []
        # At scheduling time the overlap loop has processed every result but the last.
        assert len(self.result_queue) == 1
        queued_reqs = set(self.result_queue[0][0].reqs)
        return [
            req
            for req in batch.reqs
            if req in queued_reqs
            and req.beam_group is None
            and req.next_output_finishes_by_length()
        ]

    def update_running_batch(self, batch: ScheduleBatch) -> Optional[ScheduleBatch]:
        """Update the running decoding batch in place; None skips decode this step."""
        initial_bs = batch.batch_size()

        finishing_reqs = self._reqs_finishing_inflight(batch)
        batch.filter_batch(reqs_to_exclude=finishing_reqs)
        if batch.is_empty():
            batch.batch_is_full = False
            return batch

        kv_full_retract_flag = not batch.check_decode_mem()
        if kv_full_retract_flag and finishing_reqs:
            # The queued result frees the finishing requests' KV at the end of
            # this step; decode the rest next step instead of retracting them.
            batch.batch_is_full = False
            return None
        if kv_full_retract_flag and self.enable_joint_checkpoint:
            # Degrade pins and truncate holds before retracting (or aborting)
            # a decoding request.
            kv_full_retract_flag = not self._jc_relieve_memory_pressure(
                batch.check_decode_mem, "decode"
            )

        # Check if decode out of memory
        if kv_full_retract_flag or (
            TEST_RETRACT and self.forward_ct % TEST_RETRACT_INTERVAL == 0
        ):
            if self.decode_offload_manager is not None:
                # Pending offload copies may still read the device KV that retraction frees.
                self.decode_offload_manager.drain_before_retraction()
            old_available_tokens = self.token_to_kv_pool_allocator.available_size()
            old_ratio = self.new_token_ratio_tracker.current
            mamba_allocator = getattr(
                self.tree_cache.req_to_token_pool, "mamba_allocator", None
            )
            old_mamba_available = (
                mamba_allocator.available_size()
                if mamba_allocator is not None
                else None
            )
            retracted_reqs, new_token_ratio, reqs_to_abort = batch.retract_decode()
            new_available_tokens = self.token_to_kv_pool_allocator.available_size()
            new_token_gained = new_available_tokens - old_available_tokens
            mamba_num_gained = (
                mamba_allocator.available_size() - old_mamba_available
                if mamba_allocator is not None
                else None
            )

            self.metrics_reporter.num_retracted_reqs = len(retracted_reqs)
            if self.metrics_reporter.enable_metrics and len(retracted_reqs) > 0:
                self.metrics_reporter.metrics_collector.increment_retracted_reqs(
                    num_retracted_reqs=len(retracted_reqs),
                    num_retracted_input_tokens=sum(
                        len(r.origin_input_ids) for r in retracted_reqs
                    ),
                    num_retracted_output_tokens=sum(
                        len(r.output_ids) for r in retracted_reqs
                    ),
                )
            self.new_token_ratio_tracker.current = new_token_ratio
            for req in reqs_to_abort:
                abort_reason: FINISH_ABORT = req.to_finish
                self.send_abort_output(
                    _make_abort_req(req, finished_reason=abort_reason.to_json()),
                    req,
                )
            for req in reqs_to_abort:
                # Member rows were freed inside retract_decode; the group only
                # has to leave the live set.
                self.beam_coordinator.retire_group(req)

            msg_prefix = (
                "KV cache pool is full. Retract requests. "
                if kv_full_retract_flag
                else "Testing retraction. "
            )
            msg_details = f"#retracted_reqs: {len(retracted_reqs)}, #new_tokens_gained: {new_token_gained}"
            if mamba_num_gained is not None:
                msg_details += f", #mamba_num_gained: {mamba_num_gained}"
            if kv_full_retract_flag:
                msg_details += (
                    f", #new_token_ratio: {old_ratio:.4f} -> {new_token_ratio:.4f}"
                )
            logger.warning(msg_prefix + msg_details)

            for req in retracted_reqs:
                self._add_request_to_queue(req, is_retracted=True)
        else:
            self.new_token_ratio_tracker.decay_step()

        if batch.batch_size() < initial_bs:
            batch.batch_is_full = False

        if batch.is_empty():
            return batch

        # Update batch tensors
        batch.prepare_for_decode()
        return batch

    def record_batch_in_overlap(self, batch: ScheduleBatch):
        # FIXME(lsyin): hacky way to keep a reference to avoid GPU tensors being freed by torch GC
        # NOTE: More Reliable: record all tensors into the forward stream
        # NOTE: - for all future tensors, we shall always read from future map
        #       - for all non-future tensors (produced only by schedule stream),
        #       we shall keep its reference not being release during all the forwarding pass
        # Snapshot all fields: spec V2 rebinds seq_lens / spec_info mid-forward.
        attr_snapshot = [
            getattr(batch, f.name, None) for f in dataclasses.fields(batch)
        ]
        self.batch_record_ct = (self.batch_record_ct + 1) % 2
        # List (not tuple) so that workers can register additional refs via
        # GenerationBatchResult.extra_keep_alive_refs after forward returns.
        self.batch_record_buf[self.batch_record_ct] = [batch, attr_snapshot]

    @contextmanager
    def _forward_isolation(self, batch: ScheduleBatch, *, overlap: bool):
        """Make SB transactional across one forward (overlap and non-overlap).

        1. Snapshot SB fields so V2's mid-forward mutations (forward_mode /
           input_ids / seq_lens / spec_info / ...) can be undone. V1 / non-spec
           only need sampling_info restored - V1 carries spec_info forward as
           next-iter draft input.
        2. Substitute sampling_info with a forward-only copy (orchestrator=None,
           shares the pre-accumulated penalty buffer) so V2's multiple init_new
           calls don't double-accumulate penalties.
        3. (overlap=True only) Pin (batch, snapshot) into batch_record_buf
           for 2 iters so GPU tensors in the snapshot survive the caching
           allocator past the forward stream. Must run AFTER the sampling_info
           swap so the forward-only copy gets pinned. The non-overlap (sync) path
           runs on a single stream and doesn't allocate batch_record_buf, so it
           passes overlap=False.
        """
        # 1. snapshot
        snapshot_v2_full = not batch.spec_algorithm.is_none()
        sched_snapshot = (
            {f.name: getattr(batch, f.name) for f in dataclasses.fields(batch)}
            if snapshot_v2_full
            else None
        )
        sched_sampling_info = batch.sampling_info

        # 2. sampling_info substitute
        if sched_sampling_info is not None:
            batch.sampling_info = sched_sampling_info.copy_for_forward()

        # 3. pin for 2-iter tensor lifetime (overlap path only)
        if overlap:
            self.record_batch_in_overlap(batch)

        try:
            yield
        finally:
            if snapshot_v2_full:
                for name, value in sched_snapshot.items():
                    setattr(batch, name, value)
            else:
                batch.sampling_info = sched_sampling_info

    @scheduler_stage_method(SCHEDULER_STAGE_RUN_BATCH)
    def run_batch(
        self,
        batch: ScheduleBatch,
        pp_proxy_tensors: Optional[PPProxyTensors] = None,
    ) -> Union[GenerationBatchResult, EmbeddingBatchResult]:
        """Run a batch."""
        self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
        self.forward_ct += 1
        batch.forward_iter = self.forward_ct
        batch.launch_ts = time.monotonic()
        is_split_prefill = batch.forward_mode.is_split_prefill()
        if not is_split_prefill or batch.split_index == 0:
            batch.after_idle_gap = self._sched_idled
            if is_split_prefill:
                batch.split_prefill_start = (batch.forward_iter, batch.launch_ts)
        self._sched_idled = False

        # Accumulate the prefill-token counter used by the HRRN scheduling policy. Decode / prebuilt batches contribute 0.
        if batch.extend_num_tokens:
            self.processed_tokens_counter += batch.extend_num_tokens

        if self.scripted_scheduler_hook is not None:
            self.scripted_scheduler_hook.on_run_batch(batch)

        # Whether to run the profiler
        self.profiler_manager._profile_batch_predicate(batch)
        if self.forward_sleep_time is not None:
            logger.info(f"Scheduler.run_batch sleep {self.forward_sleep_time}s")
            time.sleep(self.forward_sleep_time)

        # Place holder handling for pd-disagg decode event loop
        if batch.forward_mode.is_prebuilt():
            return self._run_batch_prebuilt(batch)

        # PD prefill: early-send cached prefix KV, overlapping the suffix forward.
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            # A load-back submitted in this build may still be writing pages that a
            # later request matched as device prefix; don't early-send them (#44070).
            load_pending = batch.hicache_consumer_index >= 0
            for req in batch.reqs:
                self.maybe_send_cached_prefix_chunk(req, allow_send=not load_pending)

        # Run forward
        if self.is_generation:
            if self.enable_overlap:
                # Self-gates on batch.spec_info.future_indices; non-spec_v2
                # no-ops (ForwardBatch.init_new lazily computes the sum).
                gpu_only_lens = (
                    _is_hip
                    and self._confidence_budget_prepare is None
                    and not getattr(self.future_map, "needs_cpu_seq_lens", True)
                )
                if not gpu_only_lens:
                    self.future_map.resolve_seq_lens_cpu(batch)
                if self._confidence_budget_prepare is not None:
                    self._confidence_budget_prepare(batch, self.future_map)

                with self.forward_stream_ctx:
                    self.forward_stream.wait_stream(self.schedule_stream)
                    if gpu_only_lens:
                        # publish_ready was recorded on forward_stream: stream order
                        # fences the gather, no host sync / event wait needed.
                        self.future_map.resolve_seq_lens_cpu(batch, stream_ordered=True)
                    # resolve consumes SB staging (prefill_input_ids_cpu /
                    # mix_running_indices). Run OUTSIDE isolation so the
                    # snapshot captures the post-consume state — restoring
                    # post-forward must not un-consume staging.
                    resolve_forward_inputs(batch, self.future_map)

                    with self._forward_isolation(batch, overlap=True):
                        future_indices = batch.req_pool_indices

                        # Spec_v2 fires on_publish mid-worker (between verify and
                        # draft_extend) so schedule prep can overlap with draft_extend.
                        # Non-spec has no later work — scheduler publishes after return.
                        fwd_kwargs = {}
                        if not batch.spec_algorithm.is_none():
                            fwd_kwargs["on_publish"] = partial(
                                self.future_map.publish, future_indices
                            )
                            # Grammar-overlap-capable workers advance the grammar FSM
                            # inside verify() before building the bitmask; hand them the
                            # barrier that resolves the previous batch's committed
                            # tokens (overlapping the target forward).
                            if batch.spec_algorithm.supports_grammar_overlap():
                                fwd_kwargs["grammar_barrier"] = (
                                    self._advance_pending_grammar
                                )

                        # FIXME: pp is not compatible with overlap
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, **fwd_kwargs
                        )
                        if batch.spec_algorithm.is_none():
                            self.future_map.publish(future_indices, batch.seq_lens + 1)
                        # Park any refs the worker wants kept alive 2 iters
                        # (cross-stream tensor lifetime; pinned in the same
                        # ring slot as the SB attr snapshot).
                        if batch_result.extra_keep_alive_refs:
                            self.batch_record_buf[self.batch_record_ct].extend(
                                batch_result.extra_keep_alive_refs
                            )
                        if self.enable_unified_memory:
                            # Record a `forward_done` event after the forward (before
                            # copy_to_cpu); lazy-compaction `_flush` gates src reuse on
                            # it. Only the unified pool's allocator exposes these hooks.
                            allocator = self.token_to_kv_pool_allocator
                            forward_done = self.device_module.Event()
                            forward_done.record(stream=self.forward_stream)
                            allocator.set_latest_forward_done_event(forward_done)
                            # Write-set classification: hand the allocator this
                            # forward's virtual out_cache_loc as a tensor ref (no GPU work).
                            allocator.set_inflight_forward(
                                forward_done,
                                batch.out_cache_loc,
                            )
                        # FIXME(lsyin): maybe move this to forward_batch_generation
                        batch_result.copy_done = self.device_module.Event()
                        if batch_result.delay_sample_func is None:
                            self._relay_forward_payload(
                                batch, future_indices, batch_result
                            )
                            if _is_hip:
                                # Cross-stream sync costs more than the tiny D2H it
                                # overlaps.
                                batch_result.copy_to_cpu(
                                    return_logprob=batch.return_logprob,
                                    return_hidden_states=batch.return_hidden_states,
                                )
                            else:
                                self._copy_result_to_cpu(batch_result, batch)
                        else:
                            batch_result.future_indices = future_indices

                # Next-iter input_ids relayed via future_map.
                batch.input_ids = None

                if not batch.spec_algorithm.is_none():
                    batch.spec_info = batch_result.next_draft_input
                    batch.spec_info.future_dsa_topk_indices_available = (
                        batch.spec_info.dsa_topk_indices is not None
                    )
                    batch.spec_info.future_indices = future_indices
            elif self.enable_pdmux and batch.forward_mode.is_split_prefill():
                resolve_forward_inputs(batch, self.future_map)
                batch_result = self.tp_worker.forward_batch_split_prefill(batch)
                self._relay_forward_payload(batch, batch.req_pool_indices, batch_result)
                batch.input_ids = None
                self._copy_auxiliary_output_to_cpu(batch, batch_result)
            elif not batch.spec_algorithm.is_none():
                is_verify_round = get_parallel().pp_size > 1 and not (
                    batch.forward_mode.is_extend() or batch.is_extend_in_batch
                )
                # The relayed tree is what the requests carry between rounds;
                # the rebuild below swaps it for this round's verify input, so
                # hold on to it and put it back once the forward is done.
                relay_input = batch.spec_info if is_verify_round else None
                if is_verify_round:
                    # PP+spec decode: every stage rebuilds the same verify
                    # input from relayed per-req state (draft lives on the
                    # last stage only).
                    self._pp_spec_rebuild_verify_input(batch)
                if not self.pp_group.is_last_rank:
                    # PP+spec: non-last stages run only their model chunk on
                    # the verify-shaped batch; sampling, accept and draft all
                    # live on the last stage. The plain tp_worker path already
                    # returns pp_hidden_states_proxy_tensors for relay.
                    resolve_forward_inputs(batch, self.future_map)
                    if is_verify_round:
                        from sglang.srt.speculative.eagle_utils import (
                            eagle_prepare_for_verify,
                        )

                        # Isolation is load-bearing: eagle_prepare_for_verify
                        # mutates SB fields (forward_mode -> TARGET_VERIFY,
                        # input_ids, out_cache_loc); without the restore the
                        # next get_next_batch_to_run treats this decode batch
                        # as extend and re-merges it (duplicate reqs).
                        with self._forward_isolation(batch, overlap=False):
                            verify_forward_batch, can_run_cuda_graph = (
                                eagle_prepare_for_verify(
                                    batch.spec_info,
                                    self.req_to_token_pool,
                                    batch,
                                    self.tp_worker,
                                )
                            )
                            batch_result = self.tp_worker.forward_batch_generation(
                                batch=None,
                                forward_batch=verify_forward_batch,
                                pp_proxy_tensors=pp_proxy_tensors,
                                is_verify=True,
                            )
                        batch_result.can_run_cuda_graph = can_run_cuda_graph
                        # The isolation above restores batch.out_cache_loc, but
                        # this stage still has to compact its own accepted-path
                        # KV once the last stage relays which nodes it kept, so
                        # the verify slots have to outlive the forward.
                        batch_result.spec_verify_out_cache_loc = (
                            verify_forward_batch.out_cache_loc
                        )
                    else:
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors
                        )
                    batch.input_ids = None
                    # The verify input is per-round; between iterations
                    # spec_info carries the relayed tree, which is
                    # merge/filter-safe.
                    batch.spec_info = relay_input
                else:
                    # Non-overlap: drive the V2 worker synchronously (no
                    # future_map relay / on_publish).
                    resolve_forward_inputs(batch, self.future_map)
                    with self._forward_isolation(batch, overlap=False):
                        batch_result = self.model_worker.forward_batch_generation(
                            batch, pp_proxy_tensors=pp_proxy_tensors
                        )
                    # The isolation restore reverted the worker's in-forward SB edits;
                    # re-apply what must carry to the next iter. Under PP the
                    # tail draft already consumed the draft input in-round, and
                    # the next round's tree comes from the relay, so the last
                    # stage carries the same relayed tree as the others.
                    batch.spec_info = (
                        relay_input
                        if is_verify_round
                        else batch_result.next_draft_input
                    )
                    new_seq_lens = batch_result.new_seq_lens
                    # Extend rounds return batch.seq_lens itself; copying it back
                    # would block the scheduler until the whole forward has run.
                    if new_seq_lens is not None and new_seq_lens is not batch.seq_lens:
                        batch.seq_lens = new_seq_lens
                        if batch.seq_lens_cpu is not None:
                            batch.seq_lens_cpu = new_seq_lens.to("cpu")
                            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
                    batch.input_ids = None  # rebuilt next iter from draft_token
                    self.update_cache_from_scheduler(batch, batch_result)
                    # Only the last PP rank owns real results requiring D2H; other ranks
                    # consume device tensors rebuilt from the output ring.
                    batch_result.copy_done = self.device_module.Event()
                    if (
                        batch_result.has_sampled_token_ids
                        and get_parallel().pp_size == 1
                    ):
                        batch_result.copy_to_cpu(
                            return_logprob=batch.return_logprob,
                            return_hidden_states=batch.return_hidden_states,
                        )
            else:
                kwargs = (
                    {"pp_proxy_tensors": pp_proxy_tensors}
                    if self.spec_algorithm.is_none()
                    else {}
                )
                resolve_forward_inputs(batch, self.future_map)
                batch_result = self.model_worker.forward_batch_generation(
                    batch, **kwargs
                )
                if batch_result.has_sampled_token_ids:
                    # Non-spec: relay via future_map, gathered next iter.
                    self._relay_forward_payload(
                        batch, batch.req_pool_indices, batch_result
                    )
                    batch.input_ids = None
                self.update_cache_from_scheduler(batch, batch_result)
                self._copy_auxiliary_output_to_cpu(batch, batch_result)

            # These 2 values are needed for processing the output, but the values can be
            # modified by overlap schedule. So we have to copy them here so that
            # we can use the correct values in output processing.
            if batch.return_logprob or batch.return_hidden_states:
                batch_result.extend_input_len_per_req = (
                    list(batch.extend_lens) if batch.forward_mode.is_extend() else None
                )
            else:
                batch_result.extend_input_len_per_req = None

            if batch.return_logprob:
                batch_result.extend_logprob_start_len_per_req = (
                    batch.extend_logprob_start_lens
                )
            else:
                batch_result.extend_logprob_start_len_per_req = None

            ret = batch_result
        else:  # embedding or reward model
            if self.enable_overlap:
                self.record_batch_in_overlap(batch)
                with self.forward_stream_ctx:
                    self.forward_stream.wait_stream(self.schedule_stream)
                    resolve_forward_inputs(batch, self.future_map)
                    pooler_output, can_run_cuda_graph = (
                        self.tp_worker.forward_batch_embedding(batch)
                    )
                    ret = EmbeddingBatchResult(
                        embeddings=pooler_output.embeddings,
                        pooled_hidden_states=pooler_output.pooled_hidden_states,
                        can_run_cuda_graph=can_run_cuda_graph,
                    )
                    ret.copy_to_cpu()
            else:
                resolve_forward_inputs(batch, self.future_map)
                pooler_output, can_run_cuda_graph = (
                    self.tp_worker.forward_batch_embedding(batch)
                )
                ret = EmbeddingBatchResult(
                    embeddings=pooler_output.embeddings,
                    pooled_hidden_states=pooler_output.pooled_hidden_states,
                    can_run_cuda_graph=can_run_cuda_graph,
                )

        if self.enable_unified_cache_external_linker:
            failed = self.tree_cache.finish_external_linker_loads(batch.reqs)
            if self.chunked_req in failed:
                # Result processing finishes the others; a chunked one is
                # released like a client abort so its next chunk never runs.
                self._pending_chunked_abort_req = self.chunked_req

        self._maybe_report_active_ranks()

        return ret

    def _maybe_report_active_ranks(self) -> None:
        if not (self.attn_dp_enabled and get_exec().moe.elastic_ep_backend is not None):
            return
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager
        from sglang.srt.elastic_ep.topology import (
            attn_replica_size,
            collapse_physical_rank_status,
        )

        inst = ElasticEPStateManager.instance()
        if inst is not None and inst.active_ranks_cpu is not None:
            dp_status = collapse_physical_rank_status(
                inst.active_ranks_cpu.tolist(),
                attn_replica_size(),
            )
            self.ipc_channels.send_to_tokenizer.send_output(
                ActiveRanksOutput(status=dp_status)
            )
        else:
            logger.debug("[Elastic EP] active rank state is unavailable")
            return

        model_runner = self.tp_worker.model_runner
        pending = model_runner._pending_elastic_scale_update
        if pending is not None:
            self.ipc_channels.send_to_tokenizer.send_output(pending)
            model_runner._pending_elastic_scale_update = None

    def _relay_forward_payload(
        self,
        batch: ScheduleBatch,
        future_indices: torch.Tensor,
        batch_result: GenerationBatchResult,
    ) -> None:
        """Stash this iter's relay payload for next iter's resolve_forward_inputs."""
        if self.spec_algorithm.is_ngram():
            if batch_result.next_draft_input is not None:
                payload = RelayPayload.from_ngram(batch_result.next_draft_input)
                self.future_map.stash(future_indices, payload)
            return
        if batch_result.next_draft_input is not None:
            payload = RelayPayload.from_draft_input(batch_result.next_draft_input)
        elif batch_result.has_sampled_token_ids:
            payload = RelayPayload(bonus_tokens=batch_result.next_token_ids)
        else:
            return
        if batch.beam_tail is not None:
            # The worker sliced the tail off before sampling, so sampled tokens
            # cover only the reqs-aligned rows; the coordinator relays the rest.
            future_indices = future_indices[: batch.beam_tail.num_base_rows]
        self.future_map.stash(future_indices, payload)
        self.beam_coordinator.maybe_select_and_relay(
            batch, batch_result, chunked_req=self.chunked_req
        )

    def _copy_auxiliary_output_to_cpu(
        self,
        batch: ScheduleBatch,
        result: GenerationBatchResult,
    ) -> None:
        logits_output = result.logits_output
        if (
            logits_output is None
            or logits_output.auxiliary_device_output is None
            or result.auxiliary_host_output is not None
        ):
            return
        # PP transports the device output to the first rank before copying it.
        if get_parallel().pp_size > 1:
            return
        if result.copy_done is not None:
            raise RuntimeError(
                "generation result has an uncopied auxiliary output after its "
                "device-to-host copy was scheduled"
            )
        result.copy_done = self.device_module.Event()
        result.copy_to_cpu(
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )

    def _copy_result_to_cpu(
        self, batch_result: GenerationBatchResult, batch: ScheduleBatch
    ) -> None:
        """Issue the result readback on copy_stream so it overlaps the next forward.

        copy_stream is a leaf gated by copy_done that forward_stream never waits
        for. Under Confidential Computing the copy would block this thread until
        the forward is done, so the worker issues it from its own thread instead.
        """
        copy_fn = partial(
            batch_result.copy_to_cpu,
            return_logprob=batch.return_logprob,
            return_hidden_states=batch.return_hidden_states,
        )
        self.copy_stream.wait_stream(self.forward_stream)
        with self.copy_stream_ctx:
            if not self.enable_async_d2h_copy:
                copy_fn()
            elif batch.return_hidden_states or batch.spec_algorithm.is_dspark():
                # Hidden states and the DSpark accept lengths are views of CUDA
                # graph buffers that the next replay rewrites; only a copy queued
                # right behind this forward reads them in time.
                copy_fn()
            else:
                batch_result.copy_done = self.async_d2h_worker.submit(copy_fn)

    def launch_batch_sample_if_needed(
        self, batch_result: GenerationBatchResult, cur_batch: ScheduleBatch
    ) -> Union[GenerationBatchResult]:
        # TODO(lsyin): make the delayed sample a default behavior after
        # unifying the forward_batch_generation interface (related to spec V2).
        if batch_result is None or batch_result.delay_sample_func is None:
            return

        with self.forward_stream_ctx:
            self.forward_stream.wait_stream(self.schedule_stream)
            _batch_result = batch_result.delay_sample_func()
            assert _batch_result is batch_result
            # Delay-sample is non-spec only; relays the sampled bonus tokens.
            self._relay_forward_payload(
                cur_batch, batch_result.future_indices, batch_result
            )

        self._copy_result_to_cpu(batch_result, cur_batch)

        # Release the closure and large GPU tensors that are no longer needed.
        # The delay_sample_func closure captures forward_batch (which holds
        # sampling_info with vocab_mask) and logits_output (which holds
        # next_token_logits). Without clearing these, they stay alive via
        # batch_result in result_queue and batch_record_buf until the next
        # iteration, causing a steady VRAM leak with structured output.
        batch_result.delay_sample_func = None
        if batch_result.logits_output is not None:
            batch_result.logits_output.next_token_logits = None

    @scheduler_stage_method(SCHEDULER_STAGE_PROCESS_BATCH_RESULT)
    def process_batch_result(
        self,
        batch: ScheduleBatch,
        result: Union[GenerationBatchResult, EmbeddingBatchResult],
    ):
        # Flush async trace ops here: in overlap mode this CPU work runs while
        # the next batch's GPU forward is in flight, giving free overlap.
        flush_trace_batch(batch.reqs)
        snapshot = self.publish_load_snapshot(force=batch.forward_mode.is_extend())
        # Router-facing gauge on the dedicated PUB socket, reusing the
        # snapshot above rather than walking the queues again.
        self.load_publisher.publish_load_stat(
            self.load_inquirer.get_loads,
            force=batch.forward_mode.is_extend(),
            snapshot=snapshot,
        )

        if batch.forward_mode.is_decode():
            self.batch_result_processor.process_batch_result_decode(batch, result)
        elif batch.forward_mode.is_extend():
            if batch.is_dllm():
                self.process_batch_result_dllm(batch, result)
            elif self.disaggregation_mode == DisaggregationMode.PREFILL:
                self.process_batch_result_disagg_prefill(batch, result)
            else:
                self.batch_result_processor.process_batch_result_prefill(batch, result)
        elif batch.forward_mode.is_prebuilt():
            self.batch_result_processor.process_batch_result_prebuilt(batch)
        elif batch.forward_mode.is_idle():
            self.batch_result_processor.process_batch_result_idle(batch, result)

        # Submit this batch's queued host backups before the next scheduler step.
        self.tree_cache.flush_pending_backups()

        self._record_step_counters(batch, result)

        self.metrics_reporter.log_batch_result_stats(batch, result)

        # Emit forward pass metrics (every iteration when enabled)
        if self.enable_fpm:
            self.metrics_reporter._emit_forward_pass_metrics(batch, result)

        self._maybe_clear_mm_inputs(batch)
        self.maybe_send_health_check_signal()
        self.metrics_reporter.update_device_timer()

    def _record_step_counters(
        self, batch: ScheduleBatch, result: GenerationBatchResult
    ) -> None:
        mode = batch.forward_mode
        is_prefill = mode.is_extend_without_speculative()
        if not (is_prefill or mode.is_decode() or mode.is_target_verify()):
            return
        if all(is_health_check_generate_req(req) for req in batch.reqs):
            return
        if is_prefill and mode.is_split_prefill():
            start_iter, start_ts = batch.split_prefill_start
        else:
            start_iter, start_ts = batch.forward_iter, batch.launch_ts
        prev = self._prev_step
        self._prev_step = (batch.forward_iter, batch.launch_ts, is_prefill)
        # An idle pass keeps forward_iter contiguous (forward_ct advances in run_batch).
        contiguous = False
        if prev is not None:
            prev_iter, prev_launch_ts, prev_is_prefill = prev
            contiguous = (
                not batch.after_idle_gap
                and prev_iter + 1 == start_iter
                and prev_is_prefill == is_prefill
            )
        if is_prefill:
            # Completion boundaries include the burst tail and scheduling overhead
            # without double-counting overlapping launch-to-result spans.
            end_ts = time.monotonic()
            prev_end_ts = self._prev_prefill_end_ts
            self._prev_prefill_end_ts = end_ts
            if prev_end_ts is not None:
                # A new burst or mode can still overlap an earlier prefill.
                start_ts = prev_end_ts if contiguous else max(start_ts, prev_end_ts)
            pauses = list(self._pause_intervals)
            if self._pause_started_at is not None:
                # A result processed while still paused excludes the pause so far.
                pauses.append((self._pause_started_at, end_ts))
            paused = sum(max(0.0, min(end_ts, b) - max(start_ts, a)) for a, b in pauses)
            step_us = int((end_ts - start_ts - paused) * 1e6)
            # Later prefill steps start at or after this end.
            while self._pause_intervals and self._pause_intervals[0][1] <= end_ts:
                self._pause_intervals.popleft()
        else:
            # Decode regression uses launch cadence and skips boundaries.
            if not contiguous:
                return
            step_us = int((batch.launch_ts - prev_launch_ts) * 1e6)
        # Only decode cadence is capped; a long prefill chunk is real busy time.
        if step_us <= 0 or (not is_prefill and step_us >= STEP_MAX_US):
            return
        if is_prefill:
            self.total_prefill_busy_us += step_us
            self.total_prefill_uncached_tokens += batch.extend_num_tokens
        else:
            batch_size = len(batch.reqs)
            _accumulate_decode_moment(
                self.decode_moment_totals,
                batch_size,
                step_us,
                result.get_num_generated_tokens(batch_size),
            )

    def maybe_send_health_check_signal(self):
        if self.return_health_check_ipcs:
            # Return some signal for the health check.
            # This is used to prevent the health check signal being blocked by long context prefill.
            # However, one minor issue is that this code path does not check the status of detokenizer manager.
            if self.rust_server is not None:
                # The zmq tokenizer socket is not consumed in Rust mode. Rust
                # probes share one heartbeat, so one acknowledgement answers
                # every probe skipped so far.
                self.return_health_check_ipcs.clear()
                self.rust_server.push_health_ack()
            else:
                self.ipc_channels.send_to_tokenizer.send_output(
                    HealthCheckOutput(
                        http_worker_ipc=self.return_health_check_ipcs.popleft()
                    )
                )

    def add_external_corpus(
        self, recv_req: AddExternalCorpusReqInput
    ) -> Optional[AddExternalCorpusReqOutput]:
        if self.external_corpus_manager is None:
            return AddExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.add(recv_req)

    def remove_external_corpus(
        self, recv_req: RemoveExternalCorpusReqInput
    ) -> RemoveExternalCorpusReqOutput:
        if self.external_corpus_manager is None:
            return RemoveExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.remove(recv_req)

    def list_external_corpora(
        self, recv_req: ListExternalCorporaReqInput
    ) -> ListExternalCorporaReqOutput:
        if self.external_corpus_manager is None:
            return ListExternalCorporaReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        return self.external_corpus_manager.list(recv_req)

    def clear_hicache_storage_wrapped(self, recv_req: ClearHiCacheReqInput):
        if self.enable_hierarchical_cache or self.enable_lmcache:
            self.tree_cache.clear_storage_backend()
            logger.info("Hierarchical cache or LMCache cleared successfully!")
            if_success = True
        else:
            logging.warning("Hierarchical cache or LMCache is not enabled.")
            if_success = False
        return ClearHiCacheReqOutput(success=if_success)

    @scheduler_stage_method(SCHEDULER_STAGE_IDLE)
    def on_idle(self):
        """Idle housekeeping: guard, check, metrics, reset, sleep."""
        self.dp_attn_adapter.drop_sync_wait_carry()
        # Flush any health-check signal deferred while the engine was busy.
        self.maybe_send_health_check_signal()

        # Publish before the fully-idle gate: a no-batch-but-not-idle stall
        # (queues parked under KV pressure / disagg transfer) has no
        # process_batch_result to publish the growing gauge, and gating here
        # froze /get_loads, DP balancing, and the LoadStat for the stall. This
        # path is polled repeatedly, so a wall-clock floor bounds the
        # O(queue) get_loads for both sinks; the fully-idle publish runs
        # post-flush below.
        fully_idle = self.is_fully_idle()
        if not fully_idle:
            self.metrics_reporter.record_scheduler_active(time.monotonic_ns())
            now = time.monotonic()
            if now - self._last_stall_publish_ts >= LOAD_STALL_REFRESH_S:
                self._last_stall_publish_ts = now
                snapshot = self.publish_load_snapshot(force=True)
                self.load_publisher.publish_load_stat(
                    self.load_inquirer.get_loads, force=True, snapshot=snapshot
                )
            if (
                self.enable_hicache_storage
                or self.disaggregation_mode != DisaggregationMode.NULL
                or self.enable_lmcache
            ):
                # Storage and transfer workers need the GIL between I/O calls.
                # Singleton PD polls no longer yield through a collective.
                time.sleep(0)
            return
        self.metrics_reporter.record_scheduler_idle()

        if self.enable_unified_memory:
            try:
                self.token_to_kv_pool_allocator.flush_opportunistic()
            except Exception:
                pass

        # memory leak check (skipped for hisparse — pool counters intentionally
        # diverge during host-backup, see _get_swa_token_info clamp).
        # Also skipped while deferred KV releases are pending: they hold pages out
        # of the allocator by design, so the pool is transiently below `total` and
        # would trip the idle leak invariant. Resumes once the holds resolve.
        deferred_pending = (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and self.disagg_decode_transfer_queue.has_pending_deferred_releases()
        )
        with self.scheduler_stage_metrics.record(SCHEDULER_STAGE_SANITY_CHECK_CACHE):
            if not self.enable_hisparse and not deferred_pending:
                has_leak, messages = self.invariant_checker._check_all_pools(
                    self.pool_stats_observer.get_pool_stats(),
                )
                if has_leak:
                    self.invariant_checker._report_leak("pool", "\n".join(messages))
                self.invariant_checker._check_req_pool()
                # Byte-conservation diagnostic (allocator-owned; static pools
                # return [] — the token identity above can't see byte leaks).
                byte_violations = (
                    self.token_to_kv_pool_allocator.verify_byte_accounting()
                )
                if byte_violations:
                    self.invariant_checker._report_leak(
                        "pool-bytes", "\n".join(byte_violations)
                    )

            # tree cache sanity check
            self.invariant_checker._check_tree_cache()

        # metrics every 30s
        self.metrics_reporter._maybe_log_idle_metrics()

        # kv event publishing
        self.kv_events_publisher.publish_kv_events()

        # reset token ratio
        self.new_token_ratio_tracker.reset()

        # Fully-idle publish, post-flush so the gauge reflects compacted KV.
        # Forced (immediate) so the busy->idle transition is never delayed.
        snapshot = self.publish_load_snapshot(force=True)
        self.load_publisher.publish_load_stat(
            self.load_inquirer.get_loads, force=True, snapshot=snapshot
        )

        # sleep until next event
        self.maybe_sleep_on_idle()
        self.metrics_reporter.record_scheduler_idle()

    def _record_scheduler_state_for_paused_engine(self) -> None:
        if self.is_fully_idle():
            self.metrics_reporter.record_scheduler_idle()
        else:
            self.metrics_reporter.record_scheduler_active(time.monotonic_ns())

    def is_fully_idle(self, for_health_check=False, ignore_waiting=False) -> bool:
        # Health check piggybacks on running requests in process_output.
        # Only running_batch + waiting_queue guarantee active GPU processing;
        # disagg queues (bootstrap/prealloc/transfer) may have items without
        # any request actually running on GPU — e.g. stuck handshake, full
        # KV cache, or stalled transfer — so they can't carry health info.
        # Batch running status
        idle = (
            self.running_batch.is_empty()
            # Joint checkpoint: paused requests hold KV.
            and not (self.enable_joint_checkpoint and self.paused_reqs)
            and self.chunked_req is None
            and not self.dllm_manager.any_staging_reqs()
            and (self.last_batch is None or self.last_batch.is_empty())
            and (not self.enable_overlap or len(self.result_queue) == 0)
            and self._pp_microbatches_drained()
            # A reload_only request waiting for a transfer slot.
            and not self.prefix_reload.has_pending()
        )

        # Waiting queues: waiting + bootstrapping + preallocation + kv transfer (decode)
        if not ignore_waiting:
            idle &= len(self.waiting_queue) == 0
        else:
            # A PD-decode request waiting with its transferred KV still owns
            # its request row; a flush would free it.
            idle &= not any(r.kv.holds_kv for r in self.waiting_queue)

        if (
            for_health_check
            and not self._engine_paused
            and self.disaggregation_mode == DisaggregationMode.DECODE
            and self.disagg_decode_prealloc_queue is not None
        ):
            idle &= len(self.disagg_decode_prealloc_queue.retracted_queue) == 0

        if not for_health_check:
            # Grammar queue and prefill inflight queue may not produce batch
            # results instantly, but they still indicate the server is not idle.
            idle &= len(self.grammar_manager.grammar_queue) == 0
            if self.disaggregation_mode == DisaggregationMode.PREFILL:
                idle &= len(self.disagg_prefill_inflight_queue) == 0
                idle &= len(self.disagg_prefill_bootstrap_queue.queue) == 0

            if self.disaggregation_mode == DisaggregationMode.DECODE:
                idle &= len(self.disagg_decode_prealloc_queue.queue) == 0
                idle &= len(self.disagg_decode_prealloc_queue.retracted_queue) == 0
                idle &= len(self.disagg_decode_transfer_queue.queue) == 0
                idle &= not self.disagg_decode_transfer_queue.has_pending_deferred_releases()
                if self.decode_offload_manager is not None:
                    idle &= len(self.decode_offload_manager.ongoing_offload) == 0

            # HiSparse: staging requests transitioning prefill -> decode
            if self.enable_hisparse:
                idle &= not self.hisparse_coordinator.has_ongoing_staging()

            # HiCache: in-flight async ops (GPU↔Host↔L3) must drain before
            # destructive operations like attach/detach/flush_cache.
            if self.enable_hierarchical_cache:
                tc = self.tree_cache
                idle &= len(tc.ongoing_write_through) == 0
                idle &= len(tc.ongoing_load_back) == 0
                if tc.enable_storage:
                    idle &= len(tc.ongoing_prefetch) == 0
                    idle &= len(tc.ongoing_backup) == 0
                    if get_memory().hicache_host_memory_mode == "buffer_only":
                        # Queued writes, staged prefetches, and in-flight
                        # storage writes still hold host staging
                        # (buffer-mode unified tree only).
                        idle &= tc.buffer_pipeline.is_idle()
            elif self.enable_lmcache:
                idle &= not self.tree_cache.has_pending_cache_operations()

        return idle

    def _pp_microbatches_drained(self) -> bool:
        if get_parallel().pp_size == 1:
            return True
        return all(x.is_empty() for x in self.running_mbs) and all(
            mb is None or mb.is_empty() for mb in self.mbs
        )

    def attach_hicache_storage_wrapped(
        self, recv_req: AttachHiCacheStorageReqInput
    ) -> AttachHiCacheStorageReqOutput:
        if not self.enable_hierarchical_cache:
            return AttachHiCacheStorageReqOutput(
                success=False, message="Hierarchical cache is not enabled."
            )

        if not self.is_fully_idle():
            return AttachHiCacheStorageReqOutput(
                success=False,
                message=(
                    "Reject attach: scheduler is not idle. "
                    f"#queue-req={len(self.waiting_queue)} "
                    f"#running-req={len(self.running_batch.reqs)}"
                ),
            )

        if not hasattr(self.tree_cache, "attach_storage_backend"):
            return AttachHiCacheStorageReqOutput(
                success=False,
                message="Current tree_cache implementation does not support dynamic attach.",
            )

        try:
            ok, msg = self.tree_cache.attach_storage_backend(
                storage_backend=recv_req.hicache_storage_backend,
                storage_backend_extra_config_json=recv_req.hicache_storage_backend_extra_config_json,
                served_model_name=get_serving().served_model_name,
                hicache_storage_prefetch_policy=recv_req.hicache_storage_prefetch_policy,
                hicache_write_policy=recv_req.hicache_write_policy,
            )
        except Exception as e:
            logger.exception("Attach HiCache storage backend failed with exception.")
            return AttachHiCacheStorageReqOutput(success=False, message=str(e))
        if ok:
            self.enable_hicache_storage = True
            hicache_fields = {
                "hicache_storage_backend": recv_req.hicache_storage_backend
            }
            if recv_req.hicache_storage_backend_extra_config_json is not None:
                hicache_fields["hicache_storage_backend_extra_config"] = (
                    recv_req.hicache_storage_backend_extra_config_json
                )
            if recv_req.hicache_storage_prefetch_policy is not None:
                hicache_fields["hicache_storage_prefetch_policy"] = (
                    recv_req.hicache_storage_prefetch_policy
                )
            if recv_req.hicache_write_policy is not None:
                hicache_fields["hicache_write_policy"] = recv_req.hicache_write_policy
            get_context().override("scheduler.attach_hicache", **hicache_fields)
            logger.info(
                f"Attached HiCache storage backend: {recv_req.hicache_storage_backend}"
            )
        return AttachHiCacheStorageReqOutput(success=ok, message=msg)

    def detach_hicache_storage_wrapped(
        self, recv_req: DetachHiCacheStorageReqInput
    ) -> DetachHiCacheStorageReqOutput:
        if not self.enable_hierarchical_cache:
            return DetachHiCacheStorageReqOutput(
                success=False, message="Hierarchical cache is not enabled."
            )

        if not self.is_fully_idle():
            return DetachHiCacheStorageReqOutput(
                success=False,
                message=(
                    "Reject detach: scheduler is not idle. "
                    f"#queue-req={len(self.waiting_queue)} "
                    f"#running-req={len(self.running_batch.reqs)}"
                ),
            )

        if not hasattr(self.tree_cache, "detach_storage_backend"):
            return DetachHiCacheStorageReqOutput(
                success=False,
                message="Current tree_cache implementation does not support dynamic detach.",
            )

        # Idempotent detach: even if scheduler thinks storage is disabled, we still
        # attempt best-effort cleanup in tree_cache (it may have leftover state).
        try:
            ok, msg = self.tree_cache.detach_storage_backend()
        except Exception as e:
            logger.exception("Detach HiCache storage backend failed with exception.")
            return DetachHiCacheStorageReqOutput(success=False, message=str(e))

        if ok or (not self.enable_hicache_storage):
            # Treat "already disabled / nothing to do" as success for idempotence.
            self.enable_hicache_storage = False
            get_context().override(
                "scheduler.detach_hicache",
                hicache_storage_backend=None,
                hicache_storage_backend_extra_config=None,
            )
            logger.info("Detached HiCache storage backend.")
            return DetachHiCacheStorageReqOutput(
                success=True, message=msg or "HiCache storage backend is detached."
            )

        return DetachHiCacheStorageReqOutput(success=False, message=msg)

    def flush_cache(self, empty_cache: bool = True):
        """Flush memory pools (e.g., KV cache, Mamba cache) and optionally empty device allocator cache."""
        if self.is_fully_idle(ignore_waiting=self._engine_paused):
            self.cur_batch_for_debug = None
            self.last_batch = None
            if self.enable_joint_checkpoint:
                # Pinned nodes do not survive the reset; drop their locks with them.
                self.pin_table.clear()
                self.jc_degraded_pins.clear()
                self.jc_expired_pins.clear()
                if self.jc_hybrid:
                    self.jc_mamba_captures.clear()
            self.prefix_linger.forget()
            self.prefix_reload.forget()
            self.tree_cache.reset()
            self.req_to_token_pool.clear()
            self.token_to_kv_pool_allocator.clear()
            self.req_to_token_pool.reset_aux_cache_allocator()
            self.grammar_manager.clear()
            self.metrics_reporter.reset_metrics()

            if self.draft_worker:
                self.draft_worker.clear_cache_pool()

            if empty_cache:
                current_platform.empty_cache()
            # Per-DP-group leader logs once: ranks within a DP group are
            # state-synchronous, but DP groups may diverge.
            if self.metrics_reporter.is_stats_logging_rank:
                logger.info("Cache flushed successfully!")
            success = True
        else:
            logging.warning(
                f"Cache not flushed because there are pending requests. "
                f"#queue-req: {len(self.waiting_queue)}, "
                f"#running-req: {len(self.running_batch.reqs)}"
            )
            success = False
        return success

    def get_internal_state(self, recv_req: GetInternalStateReq):
        return self.internal_state.get_internal_state(recv_req)

    def _hicache_l3_layout(self) -> dict:
        from sglang.srt.mem_cache.hicache_storage import disabled_l3_layout

        if not self.enable_hierarchical_cache:
            return disabled_l3_layout(
                "Hierarchical cache is disabled", page_size=self.page_size
            )

        from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
            MooncakeStore,
        )
        from sglang.srt.mem_cache.unified_cache.components import ComponentType
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

        tree_cache = self.tree_cache
        controller = tree_cache.cache_controller
        if controller is None:
            return disabled_l3_layout(
                "HiCache controller is not attached", page_size=self.page_size
            )
        storage_backend = controller.storage_backend
        if not isinstance(storage_backend, MooncakeStore):
            return disabled_l3_layout(
                "Mooncake storage is not attached",
                backend=controller.storage_backend_type,
                page_size=self.page_size,
            )

        sidecar_pool_specs = ()
        swa = None
        if isinstance(tree_cache, UnifiedRadixCache):
            sidecar_pool_specs = tree_cache.sidecar_pool_specs
            swa = tree_cache.components.get(ComponentType.SWA)
        return storage_backend.describe_l3_object_layout(
            sidecar_pool_specs=sidecar_pool_specs,
            swa_trailing_pages=swa.full_window_pages if swa is not None else None,
            page_size=self.page_size,
        )

    def get_hicache_l3_cache_layout(self, recv_req: GetHiCacheL3LayoutReq):
        """Reply with the same external L3 layout used by the startup handshake."""
        from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

        return GetHiCacheL3LayoutReqOutput(
            layout=msgspec_to_builtins(self._hicache_l3_layout())
        )

    def set_internal_state(self, recv_req: SetInternalStateReq):
        return self.internal_state.set_internal_state(recv_req)

    def save_remote_model(self, **kwargs):
        self.weight_updater.save_remote_model(kwargs)

    def save_sharded_model(self, **kwargs):
        self.weight_updater.save_sharded_model(kwargs)

    def handle_rpc_request(self, recv_req: RpcReqInput):
        # Handle RPC requests
        logger.info(
            f"handle_rpc_request: {recv_req.method}, param: {recv_req.parameters}"
        )

        success = True
        exec = None
        try:
            func = getattr(self, recv_req.method)
            if recv_req.parameters is not None:
                func(**recv_req.parameters)
            else:
                func()
        except Exception as e:
            success = False
            exec = e
            logger.error(f"Failed to call rpc {recv_req.method}: {str(e)}")

        barrier(group=self.tp_group.cpu_group)
        return RpcReqOutput(success=success, message="" if not exec else str(exec))

    def handle_update_weight_version(
        self, recv_req: UpdateWeightVersionReqInput
    ) -> UpdateWeightVersionReqOutput:
        self.record_weight_version_change(new_version=recv_req.new_version)
        return UpdateWeightVersionReqOutput()

    def record_weight_version_change(self, new_version: Optional[str]) -> None:
        if new_version is None or new_version == get_serving().weight_version:
            return

        old_version = get_serving().weight_version
        get_context().override("scheduler.weight_version", weight_version=new_version)

        live_reqs = {
            *self.collect_inflight_reqs(),
            *self.waiting_queue,
            *([self.chunked_req] if self.chunked_req is not None else []),
        }
        if self.hisparse_coordinator is not None:
            live_reqs.update(
                act.req for act in self.hisparse_coordinator.ack_staging_queue
            )
        num_recorded = record_weight_version_events(live_reqs, old_version=old_version)
        logger.info(
            f"Weight version changed. {old_version=} {new_version=} {num_recorded=}"
        )

    def collect_inflight_reqs(self) -> Set[Req]:
        return {
            req
            for batch in self._collect_inflight_batches()
            if batch is not None
            for req in batch.reqs
        }

    def _collect_inflight_batches(self) -> list[ScheduleBatch | None]:
        if get_parallel().pp_size == 1:
            inflight_batches = [self.running_batch, self.last_batch]
        else:
            inflight_batches = [*self.running_mbs, *self.mbs]
        if self.enable_continuous_input_polling and self.result_queue:
            # Polling can run intake before the newest queued batch becomes last_batch.
            inflight_batches.extend(batch for batch, _ in self.result_queue)
        return inflight_batches

    def _abort_dequeued_req(
        self, req: Req, *, finished_reason: Optional[FinishReasonDict]
    ) -> None:
        """Ends a request that was taken out of the waiting queue before it
        started, and tells the tokenizer."""
        if self.enable_joint_checkpoint and req.jc_truncate_pos is not None:
            self._jc_release_truncate_hold(req, "aborted while waiting")
        self._release_aborted_request(req)
        self.beam_coordinator.retire_group(req)
        # Without the initiator's reason the tokenizer falls back to a
        # generic abort message.
        self.send_abort_output(
            _make_abort_req(req, finished_reason=finished_reason), req
        )

    def abort_request(self, recv_req: AbortReq):
        if (chunked_req := self.chunked_req) is not None:
            if recv_req.abort_all or chunked_req.rid.startswith(recv_req.rid):
                self._pending_chunked_abort_req = chunked_req

        # todo hisparse, release resources for abort requests in hisparse coordinator
        # Abort requests still waiting for encoder embeddings (EPD language-only)
        if self.mm_receiver is not None:
            self.mm_receiver.abort_waiting_requests(recv_req)

        # Delete requests in the waiting queue
        to_del = []
        for i, req in enumerate(self.waiting_queue):
            if recv_req.abort_all or req.rid.startswith(recv_req.rid):
                to_del.append(i)

        # Sort in reverse order to avoid index issues when deleting
        for i in reversed(to_del):
            # Abort method 1: directly pop from the queue
            # This only works for requests that have not started anything.
            # We still need to send something back to TokenizerManager to clean up the state.
            req = self.waiting_queue.pop(i)
            self._abort_dequeued_req(req, finished_reason=recv_req.finished_reason)
            # For disaggregation decode mode, the request in the waiting queue has KV cache allocated.
            if self.disaggregation_mode == DisaggregationMode.DECODE:
                if get_disagg().disaggregation_decode_host_receive_threshold < 1:
                    discard_kv_cache_backup(req, self.tree_cache, "host_pool")
                if self.enable_hisparse:
                    self.hisparse_coordinator.request_finished(req)
                if req.finished_reason is None:
                    req.finished_reason = FINISH_ABORT()
                release_kv_cache(req, self.tree_cache, checkpoint=True)
            if self.disaggregation_mode == DisaggregationMode.PREFILL:
                self.release_aborted_prefill_waiting_req(req)

            # For mamba radix cache
            if req.kv.holds_mamba and self.disaggregation_mode not in (
                DisaggregationMode.PREFILL,
                DisaggregationMode.DECODE,
            ):
                release_kv_cache(req, self.tree_cache, checkpoint=False)
            logger.debug(f"Abort queued request. {req.rid=}")

        if self.dllm_config is not None:
            for req in self.dllm_manager.pop_aborted_reqs(
                recv_req.abort_all, recv_req.rid
            ):
                self._release_aborted_request(req)
                self.send_abort_output(_make_abort_req(req), req)
                if req.kv.holds_kv or req.kv.holds_mamba:
                    release_kv_cache(req, self.tree_cache, checkpoint=False)
                logger.debug(f"Abort dLLM queued request. {req.rid=}")

        # Delete the requests in the grammar queue
        # Abort method 2: call `set_finish_with_abort`
        # The request will still run one prefill forward pass.
        # In this case, we change the input_ids to be only one token to make this prefill cheap.
        self.grammar_manager.abort_requests(recv_req)

        # Delete requests not in the waiting queue when PD disaggregation is enabled
        if self.disaggregation_mode == DisaggregationMode.PREFILL:
            # Abort requests that have not yet been bootstrapped
            for req in self.disagg_prefill_bootstrap_queue.queue:
                if recv_req.abort_all or req.rid.startswith(recv_req.rid):
                    logger.debug(f"Abort bootstrap queue request. {req.rid=}")
                    self._release_aborted_request(req)

                    if hasattr(req.disagg_kv_sender, "abort"):
                        req.disagg_kv_sender.abort()
                    if get_parallel().pp_size > 1:
                        prepare_abort(req, "Aborted by AbortReq.")

            # Abort in-flight requests
            for req in self.disagg_prefill_inflight_queue:
                if recv_req.abort_all or req.rid.startswith(recv_req.rid):
                    logger.debug(f"Abort inflight queue request. {req.rid=}")
                    if hasattr(req.disagg_kv_sender, "abort"):
                        req.disagg_kv_sender.abort()

        elif self.disaggregation_mode == DisaggregationMode.DECODE:
            # Abort requests that have not yet finished preallocation
            for decode_req in self.disagg_decode_prealloc_queue.queue:
                if recv_req.abort_all or decode_req.req.rid.startswith(recv_req.rid):
                    logger.debug(f"Abort prealloc queue request. {decode_req.req.rid=}")
                    decode_req.kv_receiver.abort()
                    if get_parallel().pp_size > 1:
                        prepare_abort(decode_req.req, "Aborted by AbortReq.")

            # Abort requests waiting for kvcache to release tree cache
            for decode_req in self.disagg_decode_transfer_queue.queue:
                if recv_req.abort_all or decode_req.req.rid.startswith(recv_req.rid):
                    logger.debug(f"Abort transfer queue request. {decode_req.req.rid=}")
                    if decode_req.host_staged:
                        # Keep the host destination alive until prefill stops writing.
                        prepare_abort(decode_req.req, "Aborted by AbortReq.")
                        continue
                    # The receiver arms drain-ack accounting before sending the
                    # ABORT (see CommonKVReceiver._send_abort_notification), so
                    # an ack racing back is never dropped.
                    decode_req.kv_receiver.abort()

            # Abort requests whose KV is already backed up for retraction.
            if self.disagg_decode_prealloc_queue.retracted_queue:
                remaining_retracted = []
                for decode_req in self.disagg_decode_prealloc_queue.retracted_queue:
                    if recv_req.abort_all or decode_req.rid.startswith(recv_req.rid):
                        discard_kv_cache_backup(
                            decode_req,
                            self.tree_cache,
                            get_disagg().disaggregation_decode_retraction_backup,
                        )
                        self.send_abort_output(_make_abort_req(decode_req), decode_req)
                    else:
                        remaining_retracted.append(decode_req)
                self.disagg_decode_prealloc_queue.retracted_queue = remaining_retracted

        # Delete requests in the running batch
        for req in self.collect_inflight_reqs():
            if not req.finished() and (
                recv_req.abort_all or req.rid.startswith(recv_req.rid)
            ):
                # Abort method 3: set `to_finish`
                # The request will still run one decode forward pass.
                # Then we reuse all existing code to clean up the KV cache allocation.
                logger.debug(f"Abort running request. {req.rid=}")
                if recv_req.discard and self.enable_joint_checkpoint:
                    # Joint checkpoint discard: release_kv_cache(checkpoint=True)
                    # on finish skips the tree insert for this request.
                    req.skip_radix_cache_insert = True
                if recv_req.abort_message:
                    # Timeout aborts carry an SLA message + 503 for the client.
                    req.to_finish = FINISH_ABORT(
                        recv_req.abort_message, HTTPStatus.SERVICE_UNAVAILABLE
                    )
                else:
                    req.to_finish = FINISH_ABORT()

        if self.enable_joint_checkpoint:
            # Joint checkpoint: a paused request is in no batch. Mark it to
            # finish; _jc_pause_resume puts it back next step so it takes the
            # same one-decode-step abort path as a running request.
            for req in self.paused_reqs.values():
                if not req.finished() and (
                    recv_req.abort_all or req.rid.startswith(recv_req.rid)
                ):
                    logger.debug(f"Abort paused request. {req.rid=}")
                    if recv_req.discard:
                        req.skip_radix_cache_insert = True
                    if recv_req.abort_message:
                        req.to_finish = FINISH_ABORT(
                            recv_req.abort_message, HTTPStatus.SERVICE_UNAVAILABLE
                        )
                    else:
                        req.to_finish = FINISH_ABORT()

    def _pause_engine(self) -> Tuple[List[Req], int]:
        raise NotImplementedError()

    def pause_generation(self, recv_req: PauseGenerationReqInput):
        assert recv_req.mode in ("in_place", "retract")
        self._engine_paused = True

        if recv_req.mode == "in_place":
            # In-place pause: just set the flag and return immediately.
            # All scheduler state (running_batch, last_batch, chunked_req,
            # result_queue) is left untouched. On resume, the normal event
            # loop (get_next_batch_to_run) handles last_batch merge,
            # chunked_req cleanup, and overlap result processing through
            # the standard code paths. This avoids duplicating batch
            # manipulation logic and the accounting bugs that come with it.
            if self._pause_started_at is None:
                self._pause_started_at = time.monotonic()
            return

        if self.enable_overlap and self.last_batch:
            if (
                self.disaggregation_mode == DisaggregationMode.PREFILL
                and (req := self.chunked_req) is not None
            ):
                # Retract skips the chunk step that sets this result's KV send boundary.
                req.tmp_end_idx = min(req.extend_end, len(req.origin_input_ids))
            tmp_batch, tmp_result = self.result_queue.popleft()
            self.process_batch_result(tmp_batch, tmp_result)
        elif self.enable_overlap_mlx:
            self._drain_mlx_pending_jobs()
        # A first retract starts the pause once the in-flight result has drained.
        if self._pause_started_at is None:
            self._pause_started_at = time.monotonic()

        retract_reqs = [r for r in self.running_batch.reqs if not r.finished()]
        if (
            self.last_batch is not None
            and self.last_batch.forward_mode.is_extend()
            # A running batch that DP attention converted to extend is
            # last_batch itself; its requests are already listed above.
            and self.last_batch is not self.running_batch
            # Skip merge for disagg prefill: completed prefill requests are
            # already in disagg_prefill_inflight_queue. Merging them into
            # running_batch leaks them, since the prefill event loop never
            # calls update_running_batch to clean them up.
            and self.disaggregation_mode != DisaggregationMode.PREFILL
        ):
            retract_reqs += [r for r in self.last_batch.reqs if not r.finished()]

        if (
            self.chunked_req is not None
            and not self.chunked_req.finished()
            and self.chunked_req not in retract_reqs
            and self.disaggregation_mode != DisaggregationMode.PREFILL
        ):
            retract_reqs.append(self.chunked_req)

        if self.disaggregation_mode == DisaggregationMode.DECODE:
            # Transferred requests wait for a slot holding their row and KV;
            # retract them too, so their KV is rebuilt under the new weights.
            staged = [r for r in self.waiting_queue if r.kv.holds_kv]
            if staged:
                self.waiting_queue = [
                    r for r in self.waiting_queue if not r.kv.holds_kv
                ]
                retract_reqs += staged

        self.last_batch = None
        self.cur_batch_for_debug = None

        if self.decode_offload_manager is not None:
            # Pending offload copies may still read the device KV that retraction frees,
            # and the paused decode loop never drains them.
            self.decode_offload_manager.drain_before_retraction()
        if retract_reqs:
            # Decode-side retract always rebootstraps (recomputes the KV from
            # the prefill), so skip the device->host KV offload that release_req
            # would otherwise do; the offloaded copy would be immediately
            # discarded. Non-decode modes ignore offload_kv (they never offload).
            retract_all(
                reqs=retract_reqs,
                req_to_token_pool=self.req_to_token_pool,
                token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
                tree_cache=self.tree_cache,
                hisparse_coordinator=self.hisparse_coordinator,
                offload_kv=False,
            )
        self.running_batch.reqs = []
        for req in retract_reqs:
            if self.disaggregation_mode == DisaggregationMode.DECODE:
                if req.output_ids:
                    req.pd_rebootstrap_forced_output_id = req.output_ids.pop()
                req.pd_rebootstrap_in_progress = True
                req.time_stats.set_retract_time()
                self.disagg_decode_prealloc_queue.hold_rebootstrap(req)
            else:
                self._add_request_to_queue(req)
        self.running_batch.batch_is_full = False
        # In disagg-PREFILL, keep a live mid-chunk chunked_req rather than retract it:
        # freeing its KV under a live disagg KV-sender crashes pop_bootstrapped or
        # sends freed/reused KV to decode. Kept, it resumes prefill after the pause.
        # TODO(disagg-prefill-retract): tear the sender down (abort + release metadata
        # buffer + reset pending_bootstrap) before freeing KV, then retract for real.
        # Until then a weight-update pause leaves stale-weight prefix KV (off-policy).
        if self.disaggregation_mode != DisaggregationMode.PREFILL:
            self.chunked_req = None

        # Surface the paused state to dashboards immediately. The scheduler
        # event loop short-circuits before reaching ``on_idle`` while paused,
        # so without this hop ``gen_throughput`` retains its last non-zero
        # value and KV events are not flushed for the entire pause window
        # (e.g. across a weight update). Zero the gauge, force a one-shot
        # idle log by resetting the rate-limit timestamp, and flush pending
        # KV events.
        self.metrics_reporter.last_gen_throughput = 0.0
        if self.metrics_reporter.current_scheduler_metrics_enabled:
            self.metrics_reporter.metrics_collector.last_log_time = 0.0
            self.metrics_reporter._maybe_log_idle_metrics()
        self.kv_events_publisher.publish_kv_events()

    def continue_generation(self, recv_req: ContinueGenerationReqInput):
        if recv_req.torch_empty_cache:
            before_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            torch.cuda.empty_cache()
            after_mb = torch.cuda.memory_reserved() / (1024 * 1024)
            logger.info(
                f"[continue_generation] torch.cuda.empty_cache() called: "
                f"reserved {before_mb:.1f} MB -> {after_mb:.1f} MB "
                f"(freed {before_mb - after_mb:.1f} MB)"
            )
        # Enqueue any rebootstrap requests that were staged during a
        # retract-mode pause. Deferring until resume keeps the preallocation
        # queue empty during the pause window (so an intervening weight update
        # can flush the cache) and recomputes the prefix KV under the updated
        # weights.
        if (
            self.disaggregation_mode == DisaggregationMode.DECODE
            and self.disagg_decode_prealloc_queue is not None
        ):
            self.disagg_decode_prealloc_queue.enqueue_held_rebootstrap()
        self._engine_paused = False
        if self._pause_started_at is not None:
            self._pause_intervals.append((self._pause_started_at, time.monotonic()))
            self._pause_started_at = None

    def handle_scale_elastic_ep(
        self, recv_req: ScaleElasticEPReqInput
    ) -> ScaleElasticEPReqOutput:
        """Begin a pending elastic EP scale-up request."""
        from sglang.srt.elastic_ep.elastic_ep import ElasticEPStateManager

        old_ep_size = ElasticEPStateManager.get_effective_ep_size()
        new_ep_size = recv_req.new_ep_size
        max_ep_size = get_parallel().max_world_size

        logger.debug(
            "[Elastic EP][scale] request received: new_ep_size=%d "
            "old_ep_size=%d max_ep_size=%d",
            new_ep_size,
            old_ep_size,
            max_ep_size,
        )

        if new_ep_size <= old_ep_size:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) must be greater than current "
                    f"effective_ep_size ({old_ep_size})."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        if new_ep_size > max_ep_size:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) exceeds --max-ep-size "
                    f"({max_ep_size}). Restart with a larger --max-ep-size."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        from sglang.srt.elastic_ep.topology import attn_replica_size

        replica_size = attn_replica_size()
        if new_ep_size % replica_size != 0:
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    f"new_ep_size ({new_ep_size}) would admit an incomplete "
                    f"attention replica with size {replica_size}."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
            )
        if ElasticEPStateManager.is_scaling():
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    "A previous scale operation has not completed yet. Wait until "
                    "all pending ranks have joined before issuing another scale."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
                pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
                scale_phase=ElasticEPStateManager.get_scale_phase(),
            )

        if not ElasticEPStateManager.request_scale(new_ep_size):
            return ScaleElasticEPReqOutput(
                success=False,
                message=(
                    "Failed to queue elastic EP scale: no elastic state or "
                    "scale already pending."
                ),
                old_ep_size=old_ep_size,
                new_ep_size=new_ep_size,
                pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
                scale_phase=ElasticEPStateManager.get_scale_phase(),
            )
        if (eplb_manager := self.tp_worker.model_runner.eplb_manager) is not None:
            eplb_manager.disable_rebalance("elastic EP scale-up is pending")
        logger.debug(
            "[Elastic EP][scale] scale requested: target_ep_size=%d; "
            "waiting for a joining cohort",
            new_ep_size,
        )

        return ScaleElasticEPReqOutput(
            success=True,
            message=f"Scaling initiated from {old_ep_size} to {new_ep_size}",
            old_ep_size=old_ep_size,
            new_ep_size=new_ep_size,
            pending_ep_size=ElasticEPStateManager.get_pending_ep_size(),
            scale_phase=ElasticEPStateManager.get_scale_phase(),
        )

    def load_lora_adapter(
        self, recv_req: LoadLoRAAdapterReqInput
    ) -> LoadLoRAAdapterReqOutput:
        """In-place loading a new lora adapter from disk or huggingface."""

        result = self.tp_worker.load_lora_adapter(recv_req)
        if result.success:
            self.kv_event_lora_names.register(
                lora_id=recv_req.lora_id, lora_name=recv_req.lora_name
            )
        return result

    def load_lora_adapter_from_tensors(
        self, recv_req: LoadLoRAAdapterFromTensorsReqInput
    ) -> LoadLoRAAdapterFromTensorsReqOutput:
        """In-place loading a new lora adapter from serialized tensors."""

        result = self.tp_worker.load_lora_adapter_from_tensors(recv_req)
        if result.success:
            self.kv_event_lora_names.register(
                lora_id=recv_req.lora_id, lora_name=recv_req.lora_name
            )
        return result

    def unload_lora_adapter(
        self, recv_req: UnloadLoRAAdapterReqInput
    ) -> UnloadLoRAAdapterReqOutput:
        """Unload the lora adapter."""

        result = self.tp_worker.unload_lora_adapter(recv_req)
        return result

    def init_weights_send_group_for_remote_instance(
        self, recv_req: InitWeightsSendGroupForRemoteInstanceReqInput
    ):
        """Init the seed and client instance communication group."""
        success, message = self.tp_worker.init_weights_send_group_for_remote_instance(
            recv_req
        )
        return InitWeightsSendGroupForRemoteInstanceReqOutput(
            success=success, message=message
        )

    def send_weights_to_remote_instance(
        self, recv_req: SendWeightsToRemoteInstanceReqInput
    ):
        """Send the seed instance weights to the destination instance."""
        success, message = self.tp_worker.send_weights_to_remote_instance(recv_req)
        return SendWeightsToRemoteInstanceReqOutput(success=success, message=message)

    def slow_down(self, recv_req: SlowDownReqInput):
        t = recv_req.forward_sleep_time
        if t is not None and t <= 0:
            t = None
        self.forward_sleep_time = t
        return SlowDownReqOutput()

    def handle_pd_role_switch(self, recv_req: PdRoleSwitchReqInput):
        return role_switch.handle_pd_role_switch(self, recv_req)

    def _sync_disaggregation_mode_to_subcomponents(self):
        # Push the (possibly flipped) mode into sub-components that cache it.
        # object.__setattr__ because some are frozen dataclasses.
        for name in (
            "invariant_checker",
            "load_inquirer",
            "output_streamer",
            "batch_result_processor",
        ):
            comp = getattr(self, name, None)
            if comp is not None and hasattr(comp, "disaggregation_mode"):
                object.__setattr__(
                    comp, "disaggregation_mode", self.disaggregation_mode
                )

    def expert_distribution_handle(self, recv_req: ExpertDistributionReq):
        action = recv_req.action
        if action == ExpertDistributionReqType.START_RECORD:
            get_global_expert_distribution_recorder().start_record()
        elif action == ExpertDistributionReqType.STOP_RECORD:
            get_global_expert_distribution_recorder().stop_record()
        elif action == ExpertDistributionReqType.DUMP_RECORD:
            get_global_expert_distribution_recorder().dump_record()
        else:
            raise ValueError(f"Unrecognized ExpertDistributionReq value: {recv_req=}")
        return ExpertDistributionReqOutput()

    def open_session(self, recv_req: OpenSessionReqInput):
        output = self.session_controller.open(recv_req)
        if output.success and self.enable_session_radix_cache:
            self.tree_cache.open_radix_session(recv_req.session_id)
        if (
            get_parallel().pp_rank == 0
            and get_parallel().tp_rank == 0
            and get_parallel().attn_cp_rank == 0
        ):
            return output
        return None

    def close_session(self, recv_req: CloseSessionReqInput):
        if self.enable_session_radix_cache:
            self.tree_cache.release_radix_session(recv_req.session_id)
        if (
            recv_req.session_id in self.session_controller
            or not self.enable_session_radix_cache
        ):
            self.session_controller.close(recv_req)

    def _find_inflight_req(self, rid: str) -> Optional[Req]:
        """Exact-rid lookup among requests that hold KV (running, chunked or paused)."""
        if (req := self.paused_reqs.get(rid)) is not None:
            return req
        if (req := self.chunked_req) is not None and req.rid == rid:
            return req
        for req in self.collect_inflight_reqs():
            if req.rid == rid:
                return req
        return None

    def _jc_intake(
        self, req: Req, recv_req: TokenizedGenerateReqInput
    ) -> Optional[str]:
        """Joint checkpoint fields of a /generate at request intake, after
        every other check on ``req``: jc_pin_on_finish is validated first,
        then truncate (P3) runs, then the pin-on-finish is armed. A truncate
        that passes cuts the request it continues for good (and may hold its
        prefix), so every check that can still refuse ``req`` comes before it.
        Returns an error message (``req`` is then rejected and nothing has
        changed), or None."""
        on_finish = getattr(recv_req, "jc_pin_on_finish", None)
        if on_finish is not None:
            error_msg = self._jc_pin_on_finish_refusal(req, recv_req)
            if error_msg is not None:
                req.jc_pin_outcome = {"jc_pinned_len": 0, "jc_pin_message": error_msg}
                return error_msg
        if getattr(recv_req, "truncate", None) is not None:
            error_msg = self._jc_truncate(req, recv_req)
            if error_msg is not None:
                return error_msg
        if on_finish is not None:
            # Validated above: arming only sets fields on req.
            self._jc_arm_pin_on_finish(req, recv_req)
        return None

    def _jc_truncate(
        self, req: Req, recv_req: TokenizedGenerateReqInput
    ) -> Optional[str]:
        """Joint checkpoint P3 (truncate): ``req`` continues request
        ``recv_req.truncate.rid`` from absolute position ``pos``; its input is
        that request's first ``pos`` tokens followed by the appended ones.
        Returns an error message (``req`` is then rejected and nothing else
        has changed), or None once ``req`` may be queued as an admit-first
        request whose prefix is held in the radix tree.

        - That request is in flight (running or paused): its token ledger
          must agree with ``req``'s first ``pos`` tokens; it is cut here, at
          request intake between two steps, without a forward
          (_jc_truncate_inflight).
        - It already finished: the scheduler no longer has its ledger, so only
          a /pin_request hold on its rid covering ``pos`` vouches for the KV
          (_jc_truncate_pinned). The pin is left as it is. If that hold was
          degraded under pin pressure, the cut moves back to what of its path
          is still in the tree (_jc_truncate_degraded).
        Truncate only acts on KV known to exist: an in-flight request holds
        its own, a finished one's must be pinned. The position actually cut
        at is req.jc_truncated_at (reported to the client). On a hybrid
        (mamba) model the cut is where a saved recurrent state is, at or
        before pos (req.jc_state_at, the same position); none at all refuses.
        """
        old_rid, pos = recv_req.truncate.rid, recv_req.truncate.pos
        if not self.enable_joint_checkpoint:
            return "truncate requires --enable-kv-operations"
        if recv_req.session_params is not None:
            return "truncate cannot be combined with session_params"
        if (
            self.disaggregation_mode != DisaggregationMode.NULL
            or self.dllm_config is not None
        ):
            return "truncate is not supported with PD disaggregation or dLLM"
        if not old_rid or not isinstance(pos, int) or pos < 0:
            return f"invalid truncate target rid={old_rid!r} pos={pos!r}"
        if len(req.origin_input_ids) < pos:
            return (
                f"input_ids ({len(req.origin_input_ids)} tokens) are shorter "
                f"than truncate pos={pos}"
            )
        old = self._find_inflight_req(old_rid)
        if old is None and any(r.rid == old_rid for r in self.waiting_queue):
            return f"request {old_rid} has not finished prefill"
        cut = pos
        if old is None or old.finished():
            if old_rid not in self.pin_table and old_rid in self.jc_degraded_pins:
                error_msg, cut = self._jc_truncate_degraded(old_rid, pos, req)
            else:
                error_msg, cut = self._jc_truncate_pinned(old_rid, pos, req)
        elif self.jc_hybrid:
            error_msg, cut = self._jc_truncate_inflight_hybrid(old, req, pos)
        else:
            error_msg = self._jc_truncate_inflight(old, req, pos)
        if error_msg is not None:
            return error_msg
        # Its prefix up to the cut is in the tree; only the rest needs prefill
        # budget, so it goes ahead of the waiting queue.
        req.jc_admit_first = True
        req.jc_truncate_pos = cut
        req.jc_truncated_at = cut
        req.jc_state_at = cut if self.jc_hybrid else None
        hold = self.pin_table.get(req.rid)
        req.jc_successor_held = (
            hold.pinned_len if hold is not None and hold.successor_of is not None else 0
        )
        return None

    def _jc_truncate_pinned(
        self, old_rid: str, pos: int, req: Req
    ) -> Tuple[Optional[str], int]:
        """Truncate of a request that already finished: accepted while an
        unexpired /pin_request or pin-on-finish hold on ``old_rid`` vouches for
        its KV; returns (error, cut). The cut is ``pos`` when the hold covers
        it (page-aligned down, like the successor's prefix match), else the
        hold's length: the successor recomputes the rest. The pin is what
        keeps that KV and is left as it is; the successor's own lock takes
        over at admission."""
        pin = self.pin_table.get(old_rid)
        if (
            pin is None
            or pin.successor_of is not None
            or time.monotonic() >= pin.expires_at
        ):
            return (
                f"request {old_rid} is not running and no pin covers position {pos}"
            ), 0
        covered = pos // self.page_size * self.page_size
        cut = pos if pin.pinned_len >= covered else pin.pinned_len
        if pin.key is not None:
            error_msg = self._jc_check_pinned_path(
                old_rid=old_rid,
                key=pin.key,
                req=req,
                upto=min(pos, pin.pinned_len),
                pos=pos,
            )
            if error_msg is not None:
                return error_msg, 0
        if self.jc_hybrid and cut < pin.pinned_len:
            # The pin keeps the state at its end only; one before it needs a hold.
            if pin.key is None:
                return self._jc_no_state_message(old_rid, pos), 0
            cut, node = self._jc_prefix_node(pin.key, self._jc_page_floor(cut))
            if cut <= 0:
                return self._jc_no_state_message(old_rid, pos), 0
            self._jc_successor_hold(
                cut_rid=old_rid,
                successor_rid=req.rid,
                node=node,
                length=cut,
                key=pin.key,
            )
        logger.info(
            f"joint-checkpoint: truncate of finished rid={old_rid} at pos={pos} "
            f"via its pin (len={pin.pinned_len}): cut at {cut}; successor "
            f"rid={req.rid}"
        )
        return None, cut

    @staticmethod
    def _jc_check_pinned_path(
        *, old_rid: str, key: RadixKey, req: Req, upto: int, pos: int
    ) -> Optional[str]:
        """A truncate successor continues a pinned path only in its cache
        namespace and with the path's tokens as its input up to ``upto``."""
        if (req.extra_key, req.cache_salt) != (key.extra_key, key.cache_salt):
            return (
                f"request {req.rid} is not in the cache namespace (extra_key, "
                f"cache_salt, LoRA) of request {old_rid}"
            )
        path, ids = list(key.token_ids[:upto]), list(req.origin_input_ids[:upto])
        if path != ids:
            first = next(i for i in range(upto) if path[i] != ids[i])
            return (
                f"input_ids differ from the pinned path of request {old_rid} at "
                f"position {first} (truncate pos={pos})"
            )
        return None

    def _jc_truncate_degraded(
        self, old_rid: str, pos: int, req: Req
    ) -> Tuple[Optional[str], int]:
        """Truncate of a finished request whose pin the pressure valve degraded:
        returns (error, cut). The cut is the longest prefix of the degraded
        hold's path, up to ``pos``, still in the tree (eviction may have taken
        its tail; the successor recomputes from there, 0 if nothing is left).
        The degraded record is consumed; the cut prefix is held for the
        successor as far as the cap allows without degrading anyone."""
        rec = self.jc_degraded_pins[old_rid]
        want = min(pos, rec.pinned_len)
        error_msg = self._jc_check_pinned_path(
            old_rid=old_rid, key=rec.key, req=req, upto=want, pos=pos
        )
        if error_msg is not None:
            return error_msg, 0
        cut, node = self._jc_prefix_node(rec.key, want)
        if self.jc_hybrid and cut <= 0:
            return self._jc_no_state_message(old_rid, pos), 0
        del self.jc_degraded_pins[old_rid]
        held = 0
        if cut > 0:
            held = self._jc_successor_hold(
                cut_rid=old_rid,
                successor_rid=req.rid,
                node=node,
                length=cut,
                key=rec.key,
            )
        logger.info(
            f"joint-checkpoint: truncate of finished rid={old_rid} at pos={pos} "
            f"via its degraded pin (len={rec.pinned_len}): cut at {cut}, held "
            f"{held} for successor rid={req.rid}"
        )
        return None, cut

    def _jc_truncate_inflight(self, old: Req, req: Req, pos: int) -> Optional[str]:
        """Truncate of a running or paused request: validate, then cut it."""
        error_msg = self._jc_check_inflight(old, req, pos)
        if error_msg is None:
            self._jc_cut_inflight(old, req.rid, pos)
        return error_msg

    def _jc_check_inflight(self, old: Req, req: Req, pos: int) -> Optional[str]:
        """Why the running or paused ``old`` cannot be cut at ``pos`` for
        ``req``, or None."""
        if old is self.chunked_req or not old.kv.holds_kv:
            return f"request {old.rid} has not finished prefill"
        if old.to_finish is not None:
            return f"request {old.rid} is finishing"
        if old.session is not None and old.session.streaming:
            return "cannot truncate a streaming-session request"
        if old.skip_radix_cache_insert:
            return f"request {old.rid} is barred from the radix tree"
        input_len = len(old.origin_input_ids)
        total_len = input_len + len(old.output_ids)
        if not input_len <= pos <= total_len:
            return (
                f"truncate pos={pos} is outside [{input_len}, {total_len}] "
                f"for request {old.rid}"
            )
        # The tree keys KV by (extra_key incl. LoRA, cache_salt): elsewhere
        # the successor could not match the cut prefix.
        if (req.extra_key, req.cache_salt) != (old.extra_key, old.cache_salt):
            return (
                f"request {req.rid} is not in the cache namespace (extra_key, "
                f"cache_salt, LoRA) of request {old.rid}"
            )
        old.refresh_fill_ids()
        ledger, new_ids = old.full_untruncated_fill_ids, req.origin_input_ids
        if ledger[:pos] != new_ids[:pos]:
            first = next((i for i in range(pos) if ledger[i] != new_ids[i]), None)
            if first is not None:
                return (
                    f"input_ids differ from request {old.rid} at position "
                    f"{first} (truncate pos={pos})"
                )
        return None

    def _jc_cut_inflight(self, old: Req, successor_rid: str, pos: int) -> None:
        """Finish the validated in-flight request ``old`` at ``pos``:

        1. KV [0, pos) into the radix tree (checkpoint, same clamp as
           release_kv_cache: only KV the request owns can be keyed, i.e. up
           to kv_committed_len; checkpoint page-aligns down and moves
           old.lock / old.last_node / cache_protected_len to the node it
           ended on). What falls short of pos (a partial page; without
           overlap, the last output token, whose KV is not computed yet) is
           recomputed by the successor.
        2. A hold on that node for the successor (_jc_hold_for_successor).
        3. Finished in place: abort reason "Truncated ...", token ledger cut
           at pos, skip_radix_cache_insert so release_kv_cache writes no more
           of it to the tree and frees everything past the tree-owned prefix
           (its own lock goes too), final chunk streamed.

        Runs between scheduler steps (request intake). ``old`` stays in
        whatever batch holds it until the next filter_batch drops it as
        finished; under overlap a result still in flight for it is skipped by
        process_batch_result (finished request: no output append, no second
        release) and the streamer does not stream it again.
        """
        up_to = min(pos, old.owned_kv_len(), len(old.full_untruncated_fill_ids))
        if up_to > old.kv.cache_protected_len:
            self.tree_cache.checkpoint(old, up_to=up_to)
        # The tree holds [0, kept), ending at old.last_node. kept > pos when a
        # pin (or an earlier match) already published past the cut.
        kept = old.kv.cache_protected_len
        self._jc_hold_for_successor(old, successor_rid, kept)
        self._jc_finish_cut(old, successor_rid, pos)

    def _jc_finish_cut(self, old: Req, successor_rid: str, pos: int) -> None:
        """Step 3 of _jc_cut_inflight (and of _jc_truncate_inflight_hybrid),
        once the cut prefix is in the tree and held: finish ``old`` at
        ``pos``, release all it holds past the tree-owned prefix, and stream
        its final chunk."""
        input_len = len(old.origin_input_ids)
        total_len = input_len + len(old.output_ids)
        kept = old.kv.cache_protected_len
        old.jc_truncate_to = pos
        old.finished_reason = FINISH_ABORT(
            f"Truncated to position {pos} by joint-checkpoint truncate."
        )
        old.skip_radix_cache_insert = True
        # release_kv_cache frees [cache_protected_len, owned_kv_len) and then
        # [owned_kv_len, kv_allocated_len); owned_kv_len follows finished_len,
        # so the ledger must not be cut below the tree-owned prefix for it.
        self._jc_cut_token_ledger(old, max(pos, kept))
        note_finished = getattr(self.draft_worker, "note_request_finished", None)
        if note_finished is not None:
            note_finished(rid=old.rid, natural_stop=False)
        release_kv_cache(old, self.tree_cache, checkpoint=True)
        if kept > pos:
            self._jc_cut_token_ledger(old, pos)
        # Final chunk for the cut request's stream.
        self.output_streamer.stream_output([old], old.return_logprob)
        old.time_stats.set_completion_time()
        logger.info(
            f"joint-checkpoint: truncated rid={old.rid} to pos={pos} "
            f"(input_len={input_len}, was {total_len}, in tree {kept}); "
            f"successor rid={successor_rid}"
        )

    def _jc_hold_for_successor(self, old: Req, successor_rid: str, kept: int) -> None:
        """Lock the node ending the cut prefix [0, kept) on behalf of the
        request that continues ``old`` (_jc_successor_hold), outside the
        pressure valve: over --jc-pin-max-ratio the truncate goes ahead with a
        shorter hold (--jc-pin-overflow lru) or none."""
        if kept <= 0 or old.last_node is None:
            return
        self._jc_successor_hold(
            cut_rid=old.rid,
            successor_rid=successor_rid,
            node=old.last_node,
            length=kept,
            key=self._jc_pin_key(old, kept),
        )

    def _jc_successor_hold(
        self,
        *,
        cut_rid: str,
        successor_rid: str,
        node: Any,
        length: int,
        key: RadixKey,
    ) -> int:
        """Hold [0, length) of the path ``key`` (ending at ``node``) for the
        request that continues ``cut_rid``, keyed by its rid in pin_table with
        a JC_TRUNCATE_HOLD_TTL_S backstop, so nothing evicts the prefix before
        that request is admitted and locks it itself
        (_jc_release_truncate_hold). Outside the pressure valve: it never
        degrades another pin. Over the cap it holds the longest prefix that
        fits beside the other holds (--jc-pin-overflow lru) or nothing; the
        truncate does not depend on it (admission reuses whatever prefix is
        still in the tree). Returns the length held."""
        prev = self.pin_table.get(successor_rid)
        # The turnover budget is for pins waiting for a later use; a truncate
        # hold is released as soon as its successor is admitted.
        limit = None if self.jc_pin_budget == "turnover" else self._jc_pin_limit()
        refusal = self._jc_pin_cap_refusal(rid=successor_rid, node=node, limit=limit)
        fit = None
        if refusal is not None and self.jc_pin_overflow == "lru":
            fit = self._jc_page_floor(
                self._jc_longest_fit(rid=successor_rid, node=node, limit=limit)
            )
            if fit > 0:
                refusal = None
        if refusal is not None:
            logger.info(
                f"joint-checkpoint: truncate of rid={cut_rid} takes no hold "
                f"for successor rid={successor_rid}: {refusal}; the successor "
                f"locks the prefix when admitted"
            )
            return 0
        if fit is not None and fit < length:
            length, node = self._jc_prefix_node(key, fit)
        lock = self.tree_cache.lock(node)
        if lock is None:
            return 0
        now = time.monotonic()
        self.pin_table[successor_rid] = JcPin(
            lock=lock,
            pinned_len=length,
            pinned_at=now,
            expires_at=now + self.JC_TRUNCATE_HOLD_TTL_S,
            successor_of=cut_rid,
            key=key,
        )
        if prev is not None:
            self.tree_cache.unlock(prev.lock)
        if fit is not None:
            logger.info(
                f"joint-checkpoint: truncate of rid={cut_rid} holds {length} "
                f"for successor rid={successor_rid} under pin pressure"
            )
        return length

    def _jc_release_truncate_hold(self, req: Req, why: str) -> None:
        """Drop the truncate hold kept for ``req`` (admitted with its own tree
        lock, or aborted before admission). Client pins are not touched."""
        pin = self.pin_table.get(req.rid)
        if pin is None or pin.successor_of is None:
            return
        if why == "admitted":
            # The hold kept [0, pinned_len) from eviction, so the admission
            # match must reach it (up to the cut and the input's last token).
            reachable = min(
                pin.pinned_len, req.jc_truncated_at, len(req.origin_input_ids) - 1
            )
            if req.prefix_len < self._jc_page_floor(reachable):
                logger.warning(
                    f"joint-checkpoint: successor rid={req.rid} admitted with a "
                    f"{req.prefix_len}-token prefix under a {pin.pinned_len}-token "
                    f"truncate hold (cut at {req.jc_truncated_at})"
                )
        del self.pin_table[req.rid]
        self.tree_cache.unlock(pin.lock)
        logger.debug(
            f"joint-checkpoint: released truncate hold for rid={req.rid} "
            f"(cut from {pin.successor_of}, len={pin.pinned_len}): {why}"
        )

    @staticmethod
    def _jc_cut_token_ledger(req: Req, pos: int) -> None:
        """Cut output_ids, finished_len and the fill array at absolute ``pos``
        so the request reads as (input_ids + output_ids)[:pos]."""
        req.finished_len = pos - len(req.origin_input_ids)
        req.output_ids = req.output_ids[: req.finished_len]
        fill = req.full_untruncated_fill_ids
        if (
            fill is not req.origin_input_ids
            and fill is not req.origin_input_ids_unpadded
            and len(fill) > pos
        ):
            del fill[pos:]

    def _jc_front_waiting_queue(self) -> None:
        """Joint checkpoint P3: after the policy sort, move the successors of
        truncated requests (jc_admit_first) to the head of the waiting queue,
        keeping their relative order. Their prefix is already held in the
        radix tree, so they only need budget for the appended tokens.

        Aging: a request that is not a successor and has waited longer than
        JC_FRONT_MAX_BYPASS_S keeps its policy-order place ahead of the
        successors, unless a successor has a higher priority. Without it a
        workload whose requests are almost all successors (a streaming
        session truncates and continues on every update) starves the rest:
        under memory pressure some successor is always waiting, admission
        stops at the first refused request, and a new session's first prompt
        never reaches the head of the queue."""
        if not any(req.jc_admit_first for req in self.waiting_queue):
            return
        first = [req for req in self.waiting_queue if req.jc_admit_first]
        rest = [req for req in self.waiting_queue if not req.jc_admit_first]
        now = time.perf_counter()
        sign = (
            self.policy.priority_sign
            if getattr(self, "enable_priority_scheduling", False)
            else 0
        )
        best_first = min((req.priority or 0) * sign for req in first)
        overdue = [
            req
            for req in rest
            if req.time_stats.wait_queue_entry_time > 0.0
            and now - req.time_stats.wait_queue_entry_time > self.JC_FRONT_MAX_BYPASS_S
            and (req.priority or 0) * sign <= best_first
        ]
        if overdue:
            overdue_ids = {id(req) for req in overdue}
            rest = [req for req in rest if id(req) not in overdue_ids]
        self.waiting_queue[:] = overdue + first + rest

    def _jc_admit_first_exclusive(
        self, running_batch: ScheduleBatch
    ) -> Optional[List[Req]]:
        """Joint checkpoint P3: the truncate successors (jc_admit_first, at
        the head of the waiting queue after _jc_front_waiting_queue) to admit
        as a prefill batch of their own this step, or None for normal
        admission. A successor's prefix is held in the radix tree, so the
        batch is a few appended tokens and its step is short; sharing a
        batch with cold prompts or the next chunked-prefill chunk would make
        it as long as theirs.

        The exclusive batch holds no other waiting request and no chunk of
        self.chunked_req, which sits this round out unchanged: the chunk run
        last step was already published by stash_chunked_request at the top
        of get_next_batch_to_run (prefix_len == extend_end, so the next round
        neither stashes it again nor needs its result first), and nothing
        here touches its row, KV, lock or inflight_middle_chunks. Under
        overlap that chunk's result is processed during this step as usual.

        Bounds, so the exclusive step cannot hold normal prefill back:
        - successors are taken from the queue head while their appended
          tokens sum to at most --jc-admit-first-max-tokens (<= 0 disables);
          the rest, and an oversized first one, keep only their head-of-queue
          place under normal admission;
        - at most JC_ADMIT_FIRST_MAX_CONSECUTIVE exclusive steps in a row,
          then one normal admission round (chunk included) runs.
        Only on the plain path (no PP, disaggregation or dLLM, whose chunked
        prefill has its own bookkeeping), and not while the running batch is
        full or has no free request slot (the step would admit nothing).
        """
        picked: List[Req] = []
        if (
            self.jc_admit_first_max_tokens > 0
            and self._jc_admit_first_streak < self.JC_ADMIT_FIRST_MAX_CONSECUTIVE
            and self.waiting_queue
            and self.waiting_queue[0].jc_admit_first
            and self.dllm_config is None
            and self.disaggregation_mode == DisaggregationMode.NULL
            and get_parallel().pp_size == 1
            and not running_batch.batch_is_full
            and self.get_num_allocatable_reqs(
                len(running_batch.reqs), running_batch=running_batch
            )
            > 0
        ):
            total = 0
            for req in self.waiting_queue:
                if not req.jc_admit_first:
                    break
                total += self._jc_appended_tokens(req)
                if total > self.jc_admit_first_max_tokens:
                    break
                picked.append(req)
        if not picked:
            self._jc_admit_first_streak = 0
            return None
        self._jc_admit_first_streak += 1
        logger.debug(
            f"joint-checkpoint: exclusive admit-first prefill "
            f"rids={[req.rid for req in picked]} tokens<={total} "
            f"skipping_chunked_req={self.chunked_req is not None} "
            f"streak={self._jc_admit_first_streak}"
        )
        return picked

    def _priority_chunk_yield_reqs(
        self, running_batch: ScheduleBatch
    ) -> Optional[List[Req]]:
        """--priority-preempt-chunked-prefill: the waiting requests that outrank
        self.chunked_req by more than the preemption threshold, to admit as a
        prefill batch of their own this step, or None for normal admission.
        The chunk sits the step out as in _jc_admit_first_exclusive: its row,
        lock and computed chunks are untouched and it resumes in the first
        step with no such request waiting. The step admits only into the room
        the chunk's tail does not need. A step that admitted nothing is
        followed by a normal one, so the chunk cannot stall behind a request
        the pool cannot hold."""
        chunked = self.chunked_req
        if chunked is None:
            self._priority_chunk_yield_refused.clear()
            self._priority_chunk_yield_blocked = False
            return None
        if self._priority_chunk_yield_blocked:
            self._priority_chunk_yield_blocked = False
            return None
        if (
            not self.waiting_queue
            or self.dllm_config is not None
            or self.disaggregation_mode != DisaggregationMode.NULL
            or get_parallel().pp_size != 1
            or running_batch.batch_is_full
            or self.get_num_allocatable_reqs(
                len(running_batch.reqs), running_batch=running_batch
            )
            <= 0
        ):
            return None
        # priority_sign is -1 when higher values are scheduled first.
        sign = -self.policy.priority_sign
        picked = [
            req
            for req in self.waiting_queue
            if (req.priority - chunked.priority) * sign
            > self.priority_scheduling_preemption_threshold
            and req.rid not in self._priority_chunk_yield_refused
        ]
        if not picked:
            return None
        logger.info(
            f"priority: chunked rid={chunked.rid} (priority {chunked.priority}, "
            f"{chunked.prefix_len} of {len(chunked.full_untruncated_fill_ids)} tokens) "
            f"waits a step for {len(picked)} higher-priority request(s)"
        )
        return picked

    def _apply_request_deadlines(self) -> None:
        """Request deadlines that passed since the last step: a request that
        asked to expire and has not started is aborted, one with a deadline
        priority takes it (request_deadline.py)."""
        if not self._has_request_deadlines:
            return
        started = self.collect_inflight_reqs()
        if self.chunked_req is not None:
            started.add(self.chunked_req)
        now = time.perf_counter()
        self._note_deadline_slots(num_running=len(started), now=now)
        sweep = sweep_deadlines(waiting=self.waiting_queue, started=started, now=now)
        for req in sweep.promoted:
            logger.info(
                f"deadline: {req.rid} is due, priority {req.priority} -> {req.deadline_priority}"
            )
            req.priority, req.deadline_priority = req.deadline_priority, None
        if not sweep.expired:
            return
        expired = set(sweep.expired)
        self.waiting_queue = [req for req in self.waiting_queue if req not in expired]
        reason = FINISH_ABORT("Deadline passed before the request started.").to_json()
        for req in sweep.expired:
            logger.info(f"deadline: {req.rid} expired in the waiting queue")
            self._abort_dequeued_req(req, finished_reason=reason)

    def _deadline_holds(
        self, req: Req, running_batch: ScheduleBatch, can_run_list: List[Req]
    ) -> bool:
        """--deadline-spare-slots: whether req has slack and no spare slot is left."""
        if not self._has_request_deadlines or self.deadline_spare_slots == 0:
            return False
        running = set(running_batch.reqs) | set(can_run_list)
        if self.chunked_req is not None:
            running.add(self.chunked_req)
        now = time.perf_counter()
        self._note_deadline_slots(num_running=len(running), now=now)
        return holds_for_spare_capacity(
            req,
            num_running=len(running),
            spare_slots=self.deadline_spare_slots,
            now=now,
            taken_at=self._deadline_slots_taken_at,
            settle_s=self.deadline_spare_settle_s,
        )

    def _note_deadline_slots(self, *, num_running: int, now: float) -> None:
        self._deadline_slots_taken_at = slots_taken_at(
            self._deadline_slots_taken_at,
            num_running=num_running,
            spare_slots=self.deadline_spare_slots,
            now=now,
        )

    def _log_deadline_holds(self, held: bool) -> None:
        if held:
            self._deadline_hold_rounds += 1
        elif self._deadline_hold_rounds:
            logger.info(
                f"deadline: requests with slack waited {self._deadline_hold_rounds} "
                "prefill round(s) for spare capacity"
            )
            self._deadline_hold_rounds = 0

    def _priority_defers_prefill(self, running_batch: ScheduleBatch) -> bool:
        """--priority-decode-first: whether a running request outranks everything
        waiting for prefill by more than the preemption threshold, so this step
        decodes instead of starting a prefill batch."""
        if not self.priority_decode_first:
            return False
        defer = False
        pending = [req.priority for req in self.waiting_queue]
        if self.chunked_req is not None:
            pending.append(self.chunked_req.priority)
        # The chunked request is not decoding: it does not count as running.
        running = [
            req.priority for req in running_batch.reqs if req is not self.chunked_req
        ]
        if pending and running and not running_batch.is_prefill_only:
            # priority_sign is -1 when higher values are scheduled first.
            sign = -self.policy.priority_sign
            gap = max(p * sign for p in running) - max(p * sign for p in pending)
            defer = gap > self.priority_scheduling_preemption_threshold
        if defer:
            self._priority_decode_first_steps += 1
        elif self._priority_decode_first_steps:
            logger.info(
                f"priority: prefill waited {self._priority_decode_first_steps} "
                f"decode step(s) for a higher-priority running request"
            )
            self._priority_decode_first_steps = 0
        return defer

    def _priority_yield_admits(self, req: Req, admitted: List[Req]) -> bool:
        """Whether ``req``, prefix-matched for admission, fits the step the
        chunked request yields: the batch prefills at most one chunk's worth
        of tokens, so the step is no longer than the chunk it displaces. A
        prefix on the host tier is loaded back, not prefilled. A request that
        alone needs more keeps its place under normal admission."""
        limit = self.chunked_prefill_size or 0
        # prefix_len is the device prefix until admission loads the host part.
        extend = (
            len(req.full_untruncated_fill_ids) - req.prefix_len - req.host_hit_length
        )
        if extend > limit:
            self._priority_chunk_yield_refused.add(req.rid)
            return False
        taken = sum(r.extend_len for r in admitted)
        return taken + extend <= limit

    def _jc_chunked_req_remaining_tokens(
        self, adder: PrefillAdder, *, start: int
    ) -> int:
        """KV tokens self.chunked_req still needs from input position ``start``
        (that input, the allocation page and its decode headroom), charged in
        a round it sits out (start: its prefix_len) and, past the chunk it
        runs, in every other round (start: its extend_end). Its admission
        budgeted only one chunk, partly against evictable KV that successors
        re-lock and the valve hands to other requests; a forced continuation
        chunk does not check the pool, so nothing may be admitted into the
        room the tail needs."""
        req = self.chunked_req
        remaining_input = len(req.full_untruncated_fill_ids) - start
        return (
            adder.ceil_paged_tokens(remaining_input)
            + adder.per_req_token_overhead
            + adder._get_running_request_total_token_offset(req)
        )

    def _jc_chunk_must_wait(
        self, adder: PrefillAdder, running_batch: ScheduleBatch
    ) -> bool:
        """Joint checkpoint: whether self.chunked_req's next chunk sits this
        round out, as in an exclusive admit-first step, because the pool cannot
        hold it. Once the budget is spent a continuation chunk is no longer
        sized to the pool (PrefillBudget.available_chunk_tokens forces the
        whole chunk), so its allocation can fail with nothing left to degrade.
        Running requests free KV as they finish or are retracted; with none
        running the chunk goes ahead as before."""
        req = self.chunked_req
        if (
            not (self.enable_joint_checkpoint or self.priority_preempt_chunked_prefill)
            or req is None
            or running_batch.is_empty()
        ):
            return False
        budget = adder.memory_budget
        # Truncated as in available_chunk_tokens: a fraction of a token is no room.
        if int(budget.remaining_total) > 0:
            return False
        remaining_input = len(req.full_untruncated_fill_ids) - req.prefix_len
        need = min(remaining_input, adder.rem_chunk_tokens or remaining_input)

        def fits() -> bool:
            # remaining_total + total_offset: free plus evictable KV tokens.
            return budget.remaining_total + budget.total_offset >= need + self.page_size

        why = f"continuing chunked rid={req.rid}"
        if fits() or (
            self.pin_table
            and self._jc_relieve_memory_pressure(fits, why, tentative=True)
        ):
            return False
        logger.info(
            f"joint-checkpoint: chunked rid={req.rid} waits a round, the pool "
            f"cannot hold its next {need} tokens"
        )
        return True

    def _jc_exclusive_admits(self, req: Req, admitted: List[Req]) -> bool:
        """Whether ``req``, prefix-matched for admission, still fits the
        exclusive admit-first step: its actual extend (the prefix it reuses
        now, not the cut estimated at intake) plus the successors already in
        the batch within --jc-admit-first-max-tokens. A prefix lost to
        eviction since intake makes the step refuse it: its jc_truncate_pos
        becomes the matched length, so the estimate keeps it out of later
        exclusive steps and normal (chunked) admission takes it."""
        extend = len(req.full_untruncated_fill_ids) - req.prefix_len
        taken = sum(len(r.full_untruncated_fill_ids) - r.prefix_len for r in admitted)
        if taken + extend <= self.jc_admit_first_max_tokens:
            return True
        logger.info(
            f"joint-checkpoint: successor rid={req.rid} reuses {req.prefix_len} "
            f"tokens at admission (held at intake up to {req.jc_truncate_pos}); "
            f"its {extend}-token extend leaves the exclusive admit-first step"
        )
        req.jc_truncate_pos = req.prefix_len
        return False

    def _jc_appended_tokens(self, req: Req) -> int:
        """Prefill tokens a successor needs, estimated before its prefix
        match: its input past the truncate position, taken conservatively
        (the match stops one token short of the input, for the last token's
        logits, and at a page boundary). The whole input without a truncate
        position, which keeps such a request out of the exclusive step."""
        n = len(req.origin_input_ids)
        if req.jc_truncate_pos is None:
            return n
        held = min(req.jc_truncate_pos, n - 1) // self.page_size * self.page_size
        return max(n - held, 0)

    def pin_request(self, recv_req: PinReqInput):
        """Joint checkpoint P1: insert the running request's KV prefix
        [0, up_to) into the tree and hold it with a lock the request does not
        own, so it stays resident after the request finishes or is aborted.
        For a rid that is no longer running but still holds a pin (client
        pin or pin-on-finish hold), renew that lease instead."""
        if not self.enable_joint_checkpoint:
            return PinReqOutput(
                success=False, message="--enable-kv-operations is not set"
            )
        rid = recv_req.rid
        ttl_s = recv_req.ttl_s if recv_req.ttl_s is not None else self.jc_pin_ttl_s
        if (refusal := self._jc_ttl_refusal(ttl_s)) is not None:
            return PinReqOutput(success=False, message=refusal)
        resume_in_s = getattr(recv_req, "resume_in_s", None)
        if resume_in_s is not None and not resume_in_s >= 0:
            return PinReqOutput(
                success=False, message=f"resume_in_s must be >= 0, got {resume_in_s}"
            )
        req = self._find_inflight_req(rid)
        if req is None or req.finished() or not req.kv.holds_kv:
            return self._jc_renew_pin(
                rid=rid, up_to=recv_req.up_to, ttl_s=ttl_s, resume_in_s=resume_in_s
            )
        if req.session is not None and req.session.streaming:
            # A streaming-session turn's tree lock belongs to the session slot.
            return PinReqOutput(
                success=False, message="cannot pin a streaming-session request"
            )
        if req.skip_radix_cache_insert:
            return PinReqOutput(
                success=False, message="request is barred from the radix tree"
            )
        if self.jc_hybrid:
            return self._jc_pin_hybrid(req=req, up_to=recv_req.up_to, ttl_s=ttl_s)
        # Same clamp as release_kv_cache: only KV the request owns can be keyed.
        req.refresh_fill_ids()
        up_to = min(req.owned_kv_len(), len(req.full_untruncated_fill_ids))
        if recv_req.up_to is not None:
            up_to = min(up_to, recv_req.up_to)
        # Checked before anything touches the tree: the hold will cover the
        # path to last_node plus at most the tokens checkpoint adds past it.
        want = max(up_to, req.kv.cache_protected_len)
        refusal, degraded, fit = self._jc_make_room(
            rid=rid,
            node=req.last_node,
            extra_tokens=max(up_to - req.kv.cache_protected_len, 0),
            next_use=self._jc_next_use(ttl_s, resume_in_s),
        )
        if refusal is not None:
            return PinReqOutput(
                success=False,
                message=refusal,
                pinned_tokens_total=self._jc_pinned_tokens_total(),
                pinned_tokens_sum=self._jc_pinned_tokens_sum(),
                pins_degraded_total=self.jc_pins_degraded_total,
                pins_mem_degraded_total=self.jc_pins_mem_degraded_total,
                holds_mem_dropped_total=self.jc_holds_mem_dropped_total,
                pins_repinned_total=self.jc_pins_repinned_total,
            )
        if fit is not None and fit < req.kv.cache_protected_len:
            # Partial hold inside the request's tree path: hold the node there.
            pinned_len, node = self._jc_prefix_node(self._jc_pin_key(req, fit), fit)
        else:
            if fit is not None:
                up_to = fit
            if up_to > req.kv.cache_protected_len:
                # checkpoint page-aligns the insert and moves req.lock /
                # req.last_node to the node it ended on.
                self.tree_cache.checkpoint(req, up_to=up_to)
            # [0, cache_protected_len) is already in the tree, ending at
            # last_node; a shorter up_to is covered by holding that node.
            pinned_len, node = req.kv.cache_protected_len, req.last_node
        if not self._jc_take_hold(
            rid=rid,
            node=node,
            pinned_len=pinned_len,
            ttl_s=ttl_s,
            key=self._jc_pin_key(req, pinned_len),
            resume_in_s=resume_in_s,
        ):
            return PinReqOutput(
                success=False,
                pinned_len=0,
                message="tree did not hand out a lock",
                degraded=degraded,
                pins_degraded_total=self.jc_pins_degraded_total,
                pins_mem_degraded_total=self.jc_pins_mem_degraded_total,
                holds_mem_dropped_total=self.jc_holds_mem_dropped_total,
                pins_repinned_total=self.jc_pins_repinned_total,
            )
        out = self._jc_pin_output(pinned_len=pinned_len, ttl_s=ttl_s, degraded=degraded)
        if fit is not None:
            out.message = self._jc_partial_message(pinned_len, want)
        logger.info(
            f"joint-checkpoint: pinned rid={rid} len={pinned_len} "
            f"(requested up_to={recv_req.up_to}) expires_in_s={ttl_s} "
            f"pinned_tokens_total={out.pinned_tokens_total} "
            f"pinned_tokens_sum={out.pinned_tokens_sum} degraded={degraded}"
        )
        return out

    def _jc_renew_pin(
        self,
        *,
        rid: str,
        up_to: Optional[int],
        ttl_s: float,
        resume_in_s: Optional[float] = None,
    ) -> PinReqOutput:
        """/pin_request on a rid that is not running: restart the TTL of its
        unexpired client pin or pin-on-finish hold (not a truncate hold), or
        re-pin its degraded pin (_jc_repin_degraded). Coverage stays as it
        is; an ``up_to`` past it is refused, since the finished request's KV
        past the hold is gone."""
        pin = self.pin_table.get(rid)
        if pin is None and rid in self.jc_degraded_pins:
            return self._jc_repin_degraded(
                rid=rid, up_to=up_to, ttl_s=ttl_s, resume_in_s=resume_in_s
            )
        if (
            pin is None
            or pin.successor_of is not None
            or time.monotonic() >= pin.expires_at
        ):
            return PinReqOutput(success=False, message=f"request {rid} is not running")
        if up_to is not None and up_to > pin.pinned_len:
            return PinReqOutput(
                success=False,
                pinned_len=pin.pinned_len,
                message=(
                    f"request {rid} is not running; its pin covers "
                    f"{pin.pinned_len} tokens and cannot be extended to {up_to}"
                ),
            )
        now = time.monotonic()
        pin.pinned_at = now
        pin.expires_at = now + ttl_s
        pin.expected_use_at = None if resume_in_s is None else now + resume_in_s
        logger.info(
            f"joint-checkpoint: renewed pin rid={rid} len={pin.pinned_len} "
            f"expires_in_s={ttl_s} resume_in_s={resume_in_s}"
        )
        return self._jc_pin_output(pinned_len=pin.pinned_len, ttl_s=ttl_s)

    def _jc_repin_degraded(
        self,
        *,
        rid: str,
        up_to: Optional[int],
        ttl_s: float,
        resume_in_s: Optional[float] = None,
    ) -> PinReqOutput:
        """Renewal of a degraded pin: hold again the longest prefix of its old
        path still in the tree (eviction may have taken its tail), admitted
        like a new pin (cap, --jc-pin-overflow). pinned_len reports what
        survived; nothing surviving is a failure."""
        old = self.jc_degraded_pins[rid]
        if up_to is not None and up_to > old.pinned_len:
            return PinReqOutput(
                success=False,
                message=(
                    f"request {rid} is not running; its degraded pin covered "
                    f"{old.pinned_len} tokens and cannot be extended to {up_to}"
                ),
            )
        match = self.tree_cache.match_prefix(MatchPrefixParams(key=old.key))
        survived, node = match.device_prefix_len, match.last_device_node
        if survived <= 0:
            del self.jc_degraded_pins[rid]
            return PinReqOutput(
                success=False,
                message=(
                    f"request {rid} is not running and its degraded pin's KV "
                    f"was evicted; nothing to re-pin"
                ),
                pins_degraded_total=self.jc_pins_degraded_total,
                pins_mem_degraded_total=self.jc_pins_mem_degraded_total,
                holds_mem_dropped_total=self.jc_holds_mem_dropped_total,
                pins_repinned_total=self.jc_pins_repinned_total,
            )
        refusal, degraded, fit = self._jc_make_room(
            rid=rid, node=node, next_use=self._jc_next_use(ttl_s, resume_in_s)
        )
        pinned_len = survived
        if refusal is None and fit is not None and fit < survived:
            pinned_len, node = self._jc_prefix_node(old.key, fit)
        if refusal is None and not self._jc_take_hold(
            rid=rid,
            node=node,
            pinned_len=pinned_len,
            ttl_s=ttl_s,
            key=RadixKey(
                old.key.token_ids[:pinned_len],
                old.key.extra_key,
                cache_salt=old.key.cache_salt,
            ),
            resume_in_s=resume_in_s,
        ):
            refusal = "tree did not hand out a lock"
        if refusal is not None:
            return PinReqOutput(
                success=False,
                message=refusal,
                degraded=degraded,
                pinned_tokens_total=self._jc_pinned_tokens_total(),
                pinned_tokens_sum=self._jc_pinned_tokens_sum(),
                pins_degraded_total=self.jc_pins_degraded_total,
                pins_mem_degraded_total=self.jc_pins_mem_degraded_total,
                holds_mem_dropped_total=self.jc_holds_mem_dropped_total,
                pins_repinned_total=self.jc_pins_repinned_total,
            )
        self.jc_pins_repinned_total += 1
        logger.info(
            f"joint-checkpoint: re-pinned degraded rid={rid} len={pinned_len} "
            f"of {old.pinned_len} (in tree {survived}) expires_in_s={ttl_s} "
            f"degraded={degraded}"
        )
        out = self._jc_pin_output(pinned_len=pinned_len, ttl_s=ttl_s, degraded=degraded)
        out.repinned = True
        if fit is not None:
            out.message = self._jc_partial_message(pinned_len, survived)
        return out

    def _jc_pin_output(
        self, *, pinned_len: int, ttl_s: float, degraded: Sequence[str] = ()
    ) -> PinReqOutput:
        return PinReqOutput(
            success=True,
            pinned_len=pinned_len,
            expires_in_s=ttl_s,
            pinned_tokens_total=self._jc_pinned_tokens_total(),
            pinned_tokens_sum=self._jc_pinned_tokens_sum(),
            degraded=list(degraded),
            pins_degraded_total=self.jc_pins_degraded_total,
            pins_mem_degraded_total=self.jc_pins_mem_degraded_total,
            holds_mem_dropped_total=self.jc_holds_mem_dropped_total,
            pins_repinned_total=self.jc_pins_repinned_total,
            jc_state_at=pinned_len if self.jc_hybrid else None,
            mamba_history_slots=self._jc_mamba_history_slots(),
        )

    def _jc_ttl_refusal(self, ttl_s: float) -> Optional[str]:
        """Every hold expires: ``ttl_s`` must be in (0, --jc-pin-max-ttl-s]."""
        if not ttl_s > 0:
            return f"ttl_s must be > 0, got {ttl_s}"
        if ttl_s > self.jc_pin_max_ttl_s:
            return f"ttl_s {ttl_s} exceeds --jc-pin-max-ttl-s {self.jc_pin_max_ttl_s}"
        return None

    def _jc_pin_cap_refusal(
        self,
        *,
        rid: str,
        node: Any,
        extra_tokens: int = 0,
        free: Optional[AbstractSet[Any]] = None,
        limit: Optional[int],
    ) -> Optional[str]:
        """The pin cap's refusal for a hold of ``rid`` on the path to ``node``
        (plus ``extra_tokens`` past it), or None. ``limit``: _jc_pin_limit for
        this hold (None: no cap). Judged on the distinct tree tokens all pins
        would hold, after replacing the rid's own earlier hold: a prefix
        shared by several holds counts once. Under --jc-pin-budget exclusive
        and turnover the nodes in ``free`` (default: those in-flight requests
        hold, _jc_free_nodes) do not count."""
        if limit is None:
            return None
        if free is None:
            free = self._jc_free_nodes()
        projected = (
            self._jc_pinned_tokens_total(exclude={rid}, extra_node=node, free=free)
            + extra_tokens
        )
        if projected <= limit:
            return None
        others = self._jc_pinned_tokens_total(exclude={rid}, free=free)
        source = (
            "the pool turns over before the hold's expected use"
            if self.jc_pin_budget == "turnover"
            else f"--jc-pin-max-ratio {self.jc_pin_max_ratio} x "
            f"{self.max_total_num_tokens}"
        )
        return (
            f"pin cap exceeded: {projected} distinct pinned tokens with this hold "
            f"on {rid} ({others} without it) > limit {limit} ({source})"
        )

    def _jc_idle_tokens(self) -> int:
        """Pool tokens no in-flight request holds: free, evictable, or locked
        by something else (pins, a request that just finished, a host
        write)."""
        inflight = self.tree_cache.union_path_spans(
            [req.last_node for req in self._jc_inflight_holders()]
        )
        return (
            self.token_to_kv_pool_allocator.available_size()
            + self.tree_cache.evictable_size()
            + self.tree_cache.protected_size()
            - sum(inflight.values())
        )

    def _jc_pin_limit(self, next_use: Optional[float] = None) -> Optional[int]:
        """Most tree tokens the pins may keep beside a hold expected to be
        used at ``next_use`` (time.monotonic(); None: at once); None: no cap.
        --jc-pin-budget turnover: what the pool can keep until then, the
        tokens no in-flight request holds less what the pool evicts in the
        meantime at its recent rate. Otherwise --jc-pin-max-ratio of the
        pool."""
        if self.jc_pin_budget == "turnover":
            wait_s = 0.0 if next_use is None else max(next_use - time.monotonic(), 0.0)
            return max(
                int(self._jc_idle_tokens() - self.jc_turnover.rate() * wait_s), 0
            )
        if self.jc_pin_max_ratio <= 0:
            return None
        return int(self.jc_pin_max_ratio * self.max_total_num_tokens)

    def _jc_make_room(
        self,
        *,
        rid: str,
        node: Any,
        extra_tokens: int = 0,
        next_use: Optional[float] = None,
    ) -> Tuple[Optional[str], List[str], Optional[int]]:
        """Fit a hold of ``rid`` on the path to ``node`` (plus ``extra_tokens``)
        under --jc-pin-max-ratio. Returns (refusal, degraded rids, fit). Over
        the cap, --jc-pin-overflow refuse refuses; lru degrades other client
        pins and pin-on-finish holds, least recently touched (pinned_at)
        first, until the hold fits. If it does not fit even with all of them
        degraded, ``fit`` is the longest page-aligned prefix of the hold that
        does (the caller holds only that), with only the pins that prefix
        needs degraded; a zero-length fit refuses with nothing degraded.
        Truncate holds are never degraded. ``fit`` is None for a whole hold.

        --jc-pin-overflow next-use: the candidates are the pins expected to be
        used later than the new hold (``next_use``, time.monotonic(); None:
        later than every pin), latest first (JcPin.next_use); a new hold
        expected to be used after all of them degrades nothing and gets the
        partial hold or refusal that leaves.

        --jc-pin-budget exclusive: the cap is first re-checked for the
        in-flight requests as they are now (_jc_enforce_pin_cap, a no-op when
        they have not changed since the last check), so a request that has
        just finished (its path now kept by the pins alone) makes the other
        pins give way in valve order in this step, not in the next one after
        this hold is taken. A hold is never taken beside other holds that
        exceed the cap by themselves (then only truncate holds, which no valve
        degrades): it is refused, even where it would add no token."""
        self._jc_enforce_pin_cap()
        free = self._jc_free_nodes()
        limit = self._jc_pin_limit(next_use)
        refusal = self._jc_pin_cap_refusal(
            rid=rid, node=node, extra_tokens=extra_tokens, free=free, limit=limit
        )
        if refusal is None or self.jc_pin_overflow == "refuse":
            return refusal, [], None
        now = time.monotonic()
        candidates = self._jc_valve_order(
            [
                other
                for other, pin in self.pin_table.items()
                if other != rid
                and pin.successor_of is None
                and (
                    self.jc_pin_overflow == "lru"
                    or next_use is None
                    or self._jc_pin_use_at(pin, now) > next_use
                )
            ]
        )

        def fits(degraded: AbstractSet[str]) -> bool:
            held = self._jc_pinned_tokens_total(
                exclude=degraded | {rid}, extra_node=node, free=free
            )
            return held + extra_tokens <= limit

        victims = select_pins_to_degrade(candidates=candidates, fits=fits)
        fit = None
        if victims is None:
            others = self._jc_pinned_tokens_total(
                exclude=frozenset(candidates) | {rid}, free=free
            )
            if others > limit:
                return (
                    f"{refusal}; the other holds alone keep {others} > limit {limit}",
                    [],
                    None,
                )
            fit = self._jc_page_floor(
                self._jc_longest_fit(
                    rid=rid,
                    node=node,
                    extra_tokens=extra_tokens,
                    degraded=frozenset(candidates),
                    free=free,
                    limit=limit,
                )
            )
            if fit <= 0:
                which = (
                    "every other pin"
                    if self.jc_pin_overflow == "lru"
                    else "every pin expected to be used later"
                )
                return (
                    f"{refusal}; degrading {which} would not make room",
                    [],
                    None,
                )

            def prefix_fits(degraded: AbstractSet[str]) -> bool:
                longest = self._jc_longest_fit(
                    rid=rid,
                    node=node,
                    extra_tokens=extra_tokens,
                    degraded=degraded,
                    free=free,
                    limit=limit,
                )
                return self._jc_page_floor(longest) >= fit

            victims = select_pins_to_degrade(candidates=candidates, fits=prefix_fits)
        for victim in victims:
            self._jc_degrade_pin(victim)
        return None, victims, fit

    def _jc_longest_fit(
        self,
        *,
        rid: str,
        node: Any,
        extra_tokens: int = 0,
        degraded: AbstractSet[str] = frozenset(),
        free: Optional[AbstractSet[Any]] = None,
        limit: int,
    ) -> int:
        """Longest prefix of a hold's path (root to ``node``, then
        ``extra_tokens`` tokens not in the tree yet) whose distinct tokens fit
        under ``limit`` (_jc_pin_limit) beside the other holds, without
        ``rid``'s own and those in ``degraded``. Nodes the other holds already
        keep cost nothing, nor (--jc-pin-budget exclusive, turnover) nodes in
        ``free``."""
        if free is None:
            free = self._jc_free_nodes()
        other_nodes = [
            pin.lock.node
            for other, pin in self.pin_table.items()
            if other != rid and other not in degraded
        ]
        held = {
            node_id: span
            for node_id, span in self.tree_cache.union_path_spans(other_nodes).items()
            if node_id not in free
        }
        # Hybrid: one recurrent state per held node, and one for this hold.
        snapshots = len(set(other_nodes)) + 1
        room = limit - sum(held.values()) - self.jc_mamba_snapshot_tokens * snapshots
        fit = 0
        for node_id, start, end in self.tree_cache.path_spans(node):
            if node_id not in held and node_id not in free:
                if end - start > room:
                    return start + max(room, 0)
                room -= end - start
            fit = end
        return fit + min(extra_tokens, max(room, 0))

    def _jc_next_use(self, ttl_s: float, resume_in_s: Optional[float]) -> float:
        """When a hold about to be taken is expected to be used again
        (time.monotonic()): in resume_in_s seconds; without the hint at its
        expiry, or at once under --jc-pin-overflow expected-use."""
        if resume_in_s is None:
            resume_in_s = 0.0 if self.jc_pin_overflow == "expected-use" else ttl_s
        return time.monotonic() + resume_in_s

    @staticmethod
    def _jc_hint_text(pin: JcPin, now: float) -> str:
        if pin.expected_use_at is None:
            return "no use hint"
        return f"expected use in {pin.expected_use_at - now:+.1f}s"

    def _jc_pin_use_at(self, pin: JcPin, now: float) -> float:
        """When ``pin`` counts as used next in the valve order."""
        if self.jc_pin_overflow == "expected-use":
            return aged_expected_use_at(
                now=now, pinned_at=pin.pinned_at, expected_use_at=pin.expected_use_at
            )
        return pin.next_use()

    def _jc_page_floor(self, n: int) -> int:
        return n // self.page_size * self.page_size

    def _jc_prefix_node(self, key: RadixKey, length: int) -> Tuple[int, Any]:
        """(matched length, node) for the first ``length`` tokens of the path
        ``key``; the match splits a node there, so the hold ends exactly at
        the (page-aligned) length when that prefix is in the tree."""
        match = self.tree_cache.match_prefix(
            MatchPrefixParams(
                key=RadixKey(
                    key.token_ids[:length], key.extra_key, cache_salt=key.cache_salt
                )
            )
        )
        return match.device_prefix_len, match.last_device_node

    @staticmethod
    def _jc_partial_message(pinned_len: int, want: int) -> str:
        return (
            f"partial hold: {pinned_len} of {want} tokens fit under --jc-pin-max-ratio"
        )

    def _jc_degrade_pin(self, rid: str, *, why: str = "under pin pressure") -> None:
        """Drop a pin's lock to make room for a newer one, or because the
        pool cannot keep it until its expected use. Its KV stays in the
        tree, evictable like any unlocked node at the priority and recency it
        carries (under --radix-eviction-policy priority, behind lower-priority
        nodes, as B1 protects them)."""
        pin = self.pin_table.pop(rid)
        self.tree_cache.unlock(pin.lock)
        now = time.monotonic()
        pin.degraded_at = now
        self.jc_degraded_pins[rid] = pin
        self.jc_pins_degraded_total += 1
        logger.info(
            f"joint-checkpoint: degraded pin rid={rid} len={pin.pinned_len} "
            f"last touched {now - pin.pinned_at:.1f}s ago "
            f"({self._jc_hint_text(pin, now)}), {why}"
        )

    def _jc_relieve_memory_pressure(
        self,
        fits: Callable[[], bool],
        why: str,
        *,
        keep: Optional[str] = None,
        tentative: bool = False,
        may_evict: bool = False,
    ) -> bool:
        """Joint checkpoint memory-pressure valve: drop the locks of pins,
        then of truncate holds, one at a time until ``fits()`` (the caller's
        own capacity check, which has just failed) holds. Pins go in pressure
        valve order (_jc_valve_order: --jc-pin-overflow next-use, the one
        expected to be used latest first; otherwise the least recently
        touched first); truncate holds come last, their successor being
        queued for admission now. ``keep``: a rid left alone. ``tentative``:
        when ``fits()`` still fails with every candidate dropped, lock them
        all again and change nothing (``may_evict``: fits() may have evicted
        some of them, so only those whose path is still on the device are
        locked again; the rest are degraded). Returns whether ``fits()``
        holds.

        Once it holds, a dropped hold that made no room is taken again
        (_jc_restore_idle_drops): one whose path a running request or another
        hold still keeps frees nothing when unlocked, so degrading it would
        only cost the client its hold.

        A degraded pin is recorded like one the pin cap degrades
        (jc_degraded_pins: a renewal re-pins, a truncate cuts at what of its
        path is left in the tree), marked degraded_by_memory and counted in
        jc_pins_mem_degraded_total. A dropped truncate hold leaves its
        successor to reuse the prefix eviction leaves and recompute the rest
        (jc_holds_mem_dropped_total).

        Callers: an allocation about to fail (_jc_on_alloc_shortfall), a
        decode step about to retract (update_running_batch), a waiting request
        refused for lack of tokens (_jc_admit_under_memory_pressure). A
        request that has arrived needs the KV now; a pin only expects its
        session back. Only a failed capacity check gets here, so a run whose
        requests always fit degrades nothing. This was backlog #29, turned
        down while the pin cap was thought to keep pins out of the requests'
        way; it does not: --jc-pin-budget exclusive leaves out what in-flight
        requests hold, so pins plus in-flight KV can fill the pool, and pins,
        pin-on-finish holds and truncate holds lock KV after admission
        counted it as evictable (a truncate of a degraded pin re-locks its
        surviving path). Runs hit a scheduler OOM in a prefill allocation and
        a decode request aborted by retract_decode."""
        candidates = [rid for rid in self.pin_table if rid != keep]
        if not candidates:
            return False
        holds = [r for r in candidates if self.pin_table[r].successor_of is not None]
        pins = [r for r in candidates if self.pin_table[r].successor_of is None]
        # (rid, pin, tokens its drop made evictable)
        dropped: List[Tuple[str, JcPin, int]] = []
        ok = False
        for rid in self._jc_valve_order(pins) + self._jc_valve_order(holds):
            pin = self.pin_table.pop(rid)
            before = self.tree_cache.evictable_size()
            self.tree_cache.unlock(pin.lock)
            gained = self.tree_cache.evictable_size() - before
            dropped.append((rid, pin, gained))
            if fits():
                ok = True
                break
        if not ok and tentative and not may_evict:
            # fits() evicted nothing: the nodes are still there.
            for rid, pin, _ in reversed(dropped):
                pin.lock = self.tree_cache.lock(pin.lock.node)
                self.pin_table[rid] = pin
            return False
        if ok:
            restored = self._jc_restore_idle_drops(dropped)
        elif tentative:
            restored = self._jc_relock_surviving(dropped)
        else:
            restored = set()
        now = time.monotonic()
        for rid, pin, _ in dropped:
            if rid in restored:
                logger.info(
                    f"joint-checkpoint: kept rid={rid} len={pin.pinned_len} under "
                    f"memory pressure ({why}): "
                    + (
                        "dropping its lock freed nothing"
                        if ok
                        else "it did not help, locked again"
                    )
                )
                continue
            if pin.successor_of is not None:
                self.jc_holds_mem_dropped_total += 1
                logger.info(
                    f"joint-checkpoint: dropped truncate hold for successor "
                    f"rid={rid} (cut from {pin.successor_of}, len={pin.pinned_len}) "
                    f"under memory pressure ({why})"
                )
                continue
            pin.degraded_at = now
            pin.degraded_by_memory = True
            self.jc_degraded_pins[rid] = pin
            self.jc_pins_mem_degraded_total += 1
            logger.info(
                f"joint-checkpoint: degraded pin rid={rid} len={pin.pinned_len} "
                f"last touched {now - pin.pinned_at:.1f}s ago "
                f"({self._jc_hint_text(pin, now)}), under memory "
                f"pressure ({why})"
            )
        if not ok:
            logger.warning(
                f"joint-checkpoint: memory pressure ({why}) not relieved with "
                f"every pin and truncate hold degraded"
                + (f"; locked again: {sorted(restored)}" if tentative else "")
            )
        return ok

    def _jc_restore_idle_drops(
        self, dropped: Sequence[Tuple[str, JcPin, int]]
    ) -> AbstractSet[str]:
        """Once the memory-pressure valve's fits() holds: lock again the holds
        in ``dropped`` (rid, pin, tokens its drop made evictable) that made no
        room. A hold whose drop made nothing evictable is taken again when
        its path is still all in the tree and locking it again moves nothing
        out of the evictable set (probed: the lock's evictable delta), so the
        room fits() found is untouched. One that shared its path with a hold
        dropped after it, whose drop then freed that path, is not (the probe
        sees the delta, or eviction took the path). Matched by its recorded
        path (the node it held may have been split or evicted). Returns the
        rids taken again."""
        restored = set()
        for rid, pin, gained in reversed(dropped):
            if gained > 0 or pin.key is None:
                continue
            length, node = self._jc_prefix_node(pin.key, pin.pinned_len)
            if length < pin.pinned_len:
                continue
            before = self.tree_cache.evictable_size()
            lock = self.tree_cache.lock(node)
            if lock is None:
                continue
            if self.tree_cache.evictable_size() != before:
                self.tree_cache.unlock(lock)
                continue
            pin.lock = lock
            self.pin_table[rid] = pin
            restored.add(rid)
        return restored

    def _jc_relock_surviving(
        self, dropped: Sequence[Tuple[str, JcPin, int]]
    ) -> AbstractSet[str]:
        """A tentative memory-pressure valve whose fits() may have evicted
        device KV (a host load-back admission) and still failed: lock again
        each hold in ``dropped`` whose recorded path is still all on the
        device (matched again: the node it held may have been split or
        evicted). Returns the rids taken again."""
        restored = set()
        for rid, pin, _ in reversed(dropped):
            if pin.key is None:
                continue
            length, node = self._jc_prefix_node(pin.key, pin.pinned_len)
            if length < pin.pinned_len:
                continue
            lock = self.tree_cache.lock(node)
            if lock is None:
                continue
            pin.lock = lock
            self.pin_table[rid] = pin
            restored.add(rid)
        return restored

    def _jc_on_alloc_shortfall(self, num_tokens: int) -> bool:
        """tree_cache.jc_memory_pressure_hook (init_jc_memory_pressure_valve):
        evict_from_tree_cache could not make ``num_tokens`` KV slots
        available; degrade pins and truncate holds, evicting what each frees,
        until it can. Returns whether the slots are available now."""
        allocator = self.tree_cache.token_to_kv_pool_allocator

        def fits() -> bool:
            allocator.evict_to_free_tokens(self.tree_cache, num_tokens)
            return allocator.available_size() >= num_tokens

        return self._jc_relieve_memory_pressure(
            fits, f"allocating {num_tokens} KV slots"
        )

    def _jc_admit_under_memory_pressure(
        self, adder: PrefillAdder, req: Req
    ) -> AddReqResult:
        """``req`` was refused for lack of tokens (NO_TOKEN, not admitted):
        degrade pins and truncate holds, its own hold excepted, until the
        adder admits it, or, if it cannot fit even with all of them degraded,
        leave every one as it was. Returns the adder's last verdict.

        A request with a host hit to load back (HiCache; a truncate
        successor's prefix often is on the host) is judged the same way: the
        adder budgets the load-back's device tokens with its own extend. Its
        admission can evict device KV and still refuse (the load-back's own
        eviction, PrefillAdder.add_one_req), so when it does not get in, a
        dropped hold is taken again only where its recorded path is still all
        on the device; one eviction took stays degraded
        (_jc_relock_surviving)."""
        res = AddReqResult.NO_TOKEN

        def admitted() -> bool:
            nonlocal res
            res = adder.add_one_req(
                req,
                has_chunked_req=(self.chunked_req is not None),
                truncation_align_size=self.truncation_align_size,
            )
            # --defer-load-back: the room was found and the copy is queued;
            # the request is admitted in a later round.
            return (
                bool(adder.can_run_list) and adder.can_run_list[-1] is req
            ) or adder.defers(req)

        self._jc_relieve_memory_pressure(
            admitted,
            f"admitting rid={req.rid}",
            keep=req.rid,
            tentative=True,
            may_evict=req.needs_host_load_back(),
        )
        return res

    def _jc_take_hold(
        self,
        *,
        rid: str,
        node: Any,
        pinned_len: int,
        ttl_s: float,
        key: Optional[RadixKey],
        resume_in_s: Optional[float] = None,
    ) -> bool:
        """Lock ``node`` (ending [0, pinned_len) in the tree, whose path is
        ``key``) as the pin of ``rid`` for ``ttl_s`` seconds, expected to be
        used again in ``resume_in_s`` seconds (None: unknown). An earlier hold
        of the rid is replaced and unlocked, restarting the TTL. False, with
        nothing changed, when the tree hands out no lock."""
        new_lock = self.tree_cache.lock(node)
        if new_lock is None:
            return False
        now = time.monotonic()
        old_pin = self.pin_table.pop(rid, None)
        self.jc_degraded_pins.pop(rid, None)
        self.jc_expired_pins.pop(rid, None)
        self.pin_table[rid] = JcPin(
            lock=new_lock,
            pinned_len=pinned_len,
            pinned_at=now,
            expires_at=now + ttl_s,
            key=key,
            expected_use_at=None if resume_in_s is None else now + resume_in_s,
        )
        if old_pin is not None:
            self.tree_cache.unlock(old_pin.lock)
        return True

    @staticmethod
    def _jc_pin_key(req: Req, pinned_len: int) -> RadixKey:
        """The tree key of ``req``'s first ``pinned_len`` tokens."""
        return RadixKey(
            array("q", req.full_untruncated_fill_ids[:pinned_len]),
            req.extra_key,
            cache_salt=req.cache_salt,
        )

    def _jc_arm_pin_on_finish(
        self, req: Req, recv_req: TokenizedGenerateReqInput
    ) -> Optional[str]:
        """Joint checkpoint pin-on-finish at request intake: arm the hold that
        release_kv_cache takes (_jc_hold_on_finish) when ``req`` finishes with
        its KV written to the tree. Returns an error message for a request
        that cannot be pinned (_jc_pin_on_finish_refusal, which
        handle_generate_request checks first, before a truncate cuts
        anything). Without --enable-kv-operations the request runs
        unchanged and reports jc_pinned_len 0."""
        if not self.enable_joint_checkpoint:
            req.jc_pin_outcome = {
                "jc_pinned_len": 0,
                "jc_pin_message": "--enable-kv-operations is not set",
            }
            return None
        if (refusal := self._jc_pin_on_finish_refusal(req, recv_req)) is not None:
            return refusal
        req.jc_pin_ttl_s = recv_req.jc_pin_on_finish.ttl_s
        req.jc_finish_hold = self._jc_hold_on_finish
        # Replaced by _jc_hold_on_finish; stays when the request finishes
        # without a tree insert (discard, truncate cut, chunked-prefill abort).
        req.jc_pin_outcome = {
            "jc_pinned_len": 0,
            "jc_pin_message": "request finished without writing its KV to the radix tree",
        }
        return None

    def _jc_pin_on_finish_refusal(
        self, req: Req, recv_req: TokenizedGenerateReqInput
    ) -> Optional[str]:
        """Why ``req``'s jc_pin_on_finish cannot be armed, or None. No side
        effects. None without --enable-kv-operations (arming then only
        reports jc_pinned_len 0)."""
        if not self.enable_joint_checkpoint:
            return None
        if recv_req.session_params is not None:
            return "jc_pin_on_finish cannot be combined with session_params"
        if (
            self.disaggregation_mode != DisaggregationMode.NULL
            or self.dllm_config is not None
        ):
            return "jc_pin_on_finish is not supported with PD disaggregation or dLLM"
        if req.skip_radix_cache_insert:
            return "jc_pin_on_finish: request is barred from the radix tree"
        ttl_s = recv_req.jc_pin_on_finish.ttl_s
        if ttl_s is not None and (refusal := self._jc_ttl_refusal(ttl_s)) is not None:
            return f"jc_pin_on_finish: {refusal}"
        return None

    def _jc_hold_on_finish(self, req: Req) -> None:
        """Joint checkpoint pin-on-finish: release_kv_cache calls this once the
        finished ``req``'s KV is in the tree and before its own lock goes.
        Holds [0, cache_protected_len) exactly as /pin_request on its rid would
        (same record, TTL, cap and overflow handling). When the cap refuses,
        no hold is taken and an earlier pin on the rid stays as it was."""
        req.jc_finish_hold = None
        pinned_len = req.kv.cache_protected_len
        ttl_s = req.jc_pin_ttl_s if req.jc_pin_ttl_s is not None else self.jc_pin_ttl_s
        degraded: List[str] = []
        fit = None
        node = req.last_node
        if self.jc_hybrid and pinned_len > 0:
            # The hold ends where a recurrent state is (the match stops there).
            pinned_len, node = self._jc_prefix_node(
                self._jc_pin_key(req, pinned_len), pinned_len
            )
        if pinned_len <= 0:
            refusal = "no KV of the request is in the radix tree"
        else:
            refusal, degraded, fit = self._jc_make_room(
                rid=req.rid, node=node, next_use=self._jc_next_use(ttl_s, None)
            )
        want = pinned_len
        if refusal is None and fit is not None and fit < pinned_len:
            pinned_len, node = self._jc_prefix_node(self._jc_pin_key(req, fit), fit)
        if refusal is None and not self._jc_take_hold(
            rid=req.rid,
            node=node,
            pinned_len=pinned_len,
            ttl_s=ttl_s,
            key=self._jc_pin_key(req, pinned_len),
        ):
            refusal = "tree did not hand out a lock"
        if refusal is not None:
            req.jc_pin_outcome = {"jc_pinned_len": 0, "jc_pin_message": refusal}
        elif fit is not None:
            req.jc_pin_outcome = {
                "jc_pinned_len": pinned_len,
                "jc_pin_message": self._jc_partial_message(pinned_len, want),
            }
        else:
            req.jc_pin_outcome = {"jc_pinned_len": pinned_len}
        if self.jc_hybrid and refusal is None:
            req.jc_pin_outcome["jc_state_at"] = pinned_len
        if req.jc_pin_outcome["jc_pinned_len"] < want:
            # What the hold would have covered without the cap or a refusal:
            # the most of this path any hold can lock (the last token has no
            # KV). Absent: jc_pinned_len is all of it.
            req.jc_pin_outcome["jc_pin_lockable_len"] = want
        if degraded:
            req.jc_pin_outcome["jc_pin_degraded"] = degraded
        if refusal is not None:
            logger.info(
                f"joint-checkpoint: no pin on finish for rid={req.rid}: {refusal}"
            )
            return
        logger.info(
            f"joint-checkpoint: pinned on finish rid={req.rid} len={pinned_len} "
            f"expires_in_s={ttl_s} "
            f"pinned_tokens_total={self._jc_pinned_tokens_total()} "
            f"degraded={degraded}"
        )

    # ===== Joint checkpoint on hybrid (mamba) models =====

    def _jc_pin_hybrid(
        self, *, req: Req, up_to: Optional[int], ttl_s: float
    ) -> PinReqOutput:
        """Joint checkpoint P1 on a hybrid model. A recurrent state only
        returns to positions where it was saved, so the hold ends on a node
        holding the state at its end (pinned_len == jc_state_at). ``up_to``
        (page-aligned down; None means the head) is compared with the head,
        kv_committed_len, the position the request's latest launched forward
        leaves its state at (under overlap that forward may be in flight):

        - past it: registered and captured exactly when decode gets there
          (_jc_resolve_mamba_captures); the response says it is not in effect;
        - at it: exact from the working slot without overlap, or from the
          in-flight step's track when it tracks; otherwise as below;
        - before it: the nearest saved state at or before ``up_to``.
        """
        if req is self.chunked_req:
            return PinReqOutput(
                success=False, message=f"request {req.rid} has not finished prefill"
            )
        req.refresh_fill_ids()
        head = req.kv.kv_committed_len
        target = self._jc_page_floor(head if up_to is None else up_to)
        kind = classify_pin_target(
            target=target,
            head=head,
            overlap=self.enable_overlap,
            head_tracked=head % mamba_track_grid(self.tree_cache.page_size) == 0
            or head == req.jc_mamba_capture_at,
        )
        self._jc_cancel_mamba_capture(req.rid)
        if kind == "capture":
            return self._jc_register_mamba_capture(
                req=req, target=target, head=head, ttl_s=ttl_s
            )
        return self._jc_pin_mamba_state(
            req=req,
            target=target,
            ttl_s=ttl_s,
            states=self._jc_mamba_states(req, with_copy=kind == "copy"),
        )

    def _jc_register_mamba_capture(
        self, *, req: Req, target: int, head: int, ttl_s: float
    ) -> PinReqOutput:
        """Have decode track the state at ``target`` and pin it then. An
        earlier pin on the rid stays until that happens."""
        req.jc_mamba_capture_at = target
        self.jc_mamba_captures[req.rid] = JcMambaCapture(target=target, ttl_s=ttl_s)
        pin = self.pin_table.get(req.rid)
        held = pin.pinned_len if pin is not None else 0
        logger.info(
            f"joint-checkpoint: registered mamba capture rid={req.rid} at "
            f"{target} (head {head})"
        )
        return PinReqOutput(
            success=True,
            pinned_len=held,
            message=(
                f"registered: the state at position {target} is captured when "
                f"decode reaches it (now at {head}); the pin takes effect then"
            ),
            pinned_tokens_total=self._jc_pinned_tokens_total(),
            pinned_tokens_sum=self._jc_pinned_tokens_sum(),
            pins_degraded_total=self.jc_pins_degraded_total,
            pins_mem_degraded_total=self.jc_pins_mem_degraded_total,
            holds_mem_dropped_total=self.jc_holds_mem_dropped_total,
            pins_repinned_total=self.jc_pins_repinned_total,
            jc_state_at=held if pin is not None else None,
            jc_capture_at=target,
            mamba_history_slots=self._jc_mamba_history_slots(),
        )

    def _jc_pin_mamba_state(
        self,
        *,
        req: Req,
        target: int,
        ttl_s: float,
        states: List[JcMambaState],
    ) -> PinReqOutput:
        """Hold the running ``req``'s KV and state at the nearest of
        ``states`` at or before ``target``, under the pin cap and overflow
        policy of /pin_request (a partial fit moves to an earlier state)."""
        rid = req.rid
        choices = select_mamba_states(states, target)
        if not choices:
            return PinReqOutput(
                success=False, message=self._jc_no_state_message(rid, target)
            )
        anchor, extra_tokens = self._jc_mamba_hold_anchor(req, choices[0].seqlen)
        refusal, degraded, fit = self._jc_make_room(
            rid=rid, node=anchor, extra_tokens=extra_tokens
        )
        if refusal is None and fit is not None:
            choices = select_mamba_states(choices, self._jc_page_floor(fit))
            if not choices:
                refusal = self._jc_no_state_message(rid, fit)
        published = None
        if refusal is None:
            published = self._jc_publish_mamba_state(req, choices)
            if published is None:
                refusal = f"no free mamba slot to publish the state of request {rid}"
        if published is not None and not self._jc_take_hold(
            rid=rid,
            node=published[1],
            pinned_len=published[0],
            ttl_s=ttl_s,
            key=self._jc_pin_key(req, published[0]),
        ):
            refusal = "tree did not hand out a lock"
        if refusal is not None:
            return PinReqOutput(
                success=False,
                message=refusal,
                degraded=degraded,
                pinned_tokens_total=self._jc_pinned_tokens_total(),
                pinned_tokens_sum=self._jc_pinned_tokens_sum(),
                pins_degraded_total=self.jc_pins_degraded_total,
                pins_mem_degraded_total=self.jc_pins_mem_degraded_total,
                holds_mem_dropped_total=self.jc_holds_mem_dropped_total,
                pins_repinned_total=self.jc_pins_repinned_total,
                mamba_history_slots=self._jc_mamba_history_slots(),
            )
        pinned_len = published[0]
        out = self._jc_pin_output(pinned_len=pinned_len, ttl_s=ttl_s, degraded=degraded)
        if fit is not None:
            out.message = self._jc_partial_message(pinned_len, target)
        elif pinned_len < target:
            out.message = (
                f"recurrent state saved at {pinned_len}, not at {target}: a "
                f"continuation recomputes [{pinned_len}, {target})"
            )
        logger.info(
            f"joint-checkpoint: pinned rid={rid} len={pinned_len} (target "
            f"{target}) expires_in_s={ttl_s} "
            f"pinned_tokens_total={out.pinned_tokens_total} "
            f"mamba_history_slots={out.mamba_history_slots} degraded={degraded}"
        )
        return out

    def _jc_resolve_mamba_captures(self) -> None:
        """Pins registered for a position decode had not reached: once the
        step reaching it has been processed, pin the state there (its track;
        the nearest saved state before it if the track was lost). A request
        that finished first drops its registration."""
        for rid, capture in list(self.jc_mamba_captures.items()):
            req = self._find_inflight_req(rid)
            if req is None or req.finished() or not req.kv.holds_kv:
                del self.jc_mamba_captures[rid]
                logger.info(
                    f"joint-checkpoint: dropped mamba capture rid={rid} at "
                    f"{capture.target}: the request finished first"
                )
                continue
            if len(req.origin_input_ids) + len(req.output_ids) <= capture.target:
                continue
            del self.jc_mamba_captures[rid]
            req.jc_mamba_capture_at = None
            req.refresh_fill_ids()
            out = self._jc_pin_mamba_state(
                req=req,
                target=capture.target,
                ttl_s=capture.ttl_s,
                states=self._jc_mamba_states(
                    req, with_copy=self._jc_can_copy_head(req, capture.target)
                ),
            )
            logger.info(
                f"joint-checkpoint: mamba capture rid={rid} at {capture.target}: "
                f"success={out.success} pinned_len={out.pinned_len} {out.message}"
            )

    def _jc_cancel_mamba_capture(self, rid: str) -> None:
        if self.jc_mamba_captures.pop(rid, None) is None:
            return
        req = self._find_inflight_req(rid)
        if req is not None:
            req.jc_mamba_capture_at = None

    def _jc_truncate_inflight_hybrid(
        self, old: Req, req: Req, pos: int
    ) -> Tuple[Optional[str], int]:
        """Truncate of a running or paused request on a hybrid model: cut at
        the nearest saved state at or before ``pos`` (published to the tree if
        it is not there yet and held for ``req``); returns (error, cut). No
        state at all refuses rather than recompute from the start."""
        error_msg = self._jc_check_inflight(old, req, pos)
        if error_msg is not None:
            return error_msg, 0
        target = self._jc_page_floor(
            min(pos, old.owned_kv_len(), len(old.full_untruncated_fill_ids))
        )
        states = self._jc_mamba_states(
            old, with_copy=self._jc_can_copy_head(old, target)
        )
        published = self._jc_publish_mamba_state(
            old, select_mamba_states(states, target)
        )
        if published is None:
            return self._jc_no_state_message(old.rid, pos), 0
        cut, node = published
        self._jc_successor_hold(
            cut_rid=old.rid,
            successor_rid=req.rid,
            node=node,
            length=cut,
            key=self._jc_pin_key(old, cut),
        )
        self._jc_finish_cut(old, req.rid, pos)
        return None, cut

    def _jc_can_copy_head(self, req: Req, target: int) -> bool:
        """Without overlap no forward is in flight between steps, so the
        working slot holds the state at kv_committed_len exactly."""
        return not self.enable_overlap and target == req.kv.kv_committed_len

    def _jc_mamba_states(self, req: Req, *, with_copy: bool) -> List[JcMambaState]:
        """The recurrent states ``req`` can return to: mamba values on its
        tree path, its snapshot history, its decode track buffer and, with
        ``with_copy``, its working slot at kv_committed_len."""
        pool = self.req_to_token_pool
        states = [
            JcMambaState(seqlen=end, source="tree", node=node)
            for node, end in self.tree_cache.mamba_state_nodes(req.last_node)
        ]
        states += [
            JcMambaState(seqlen=snap.seqlen, source="ring")
            for snap in pool.jc_mamba_history.snapshots(req.kv.req_pool_idx)
        ]
        states += track_states(
            req, track_buffer_size=pool.mamba_ping_pong_track_buffer_size
        )
        if with_copy:
            states.append(JcMambaState(seqlen=req.kv.kv_committed_len, source="copy"))
        return states

    def _jc_mamba_hold_anchor(self, req: Req, seqlen: int) -> Tuple[Any, int]:
        """(node, extra tokens) to weigh a hold ending at ``seqlen`` on
        ``req``'s path in the pin cap before it is published: the deepest
        path node ending at or before it, and the tokens past that node."""
        if seqlen >= req.kv.cache_protected_len:
            return req.last_node, seqlen - req.kv.cache_protected_len
        node, end = self.tree_cache.root_node_handle(req.extra_key), 0
        for node_id, _, path_end in self.tree_cache.path_spans(req.last_node):
            if path_end > seqlen:
                break
            node, end = node_id, path_end
        return node, seqlen - end

    def _jc_publish_mamba_state(
        self, req: Req, choices: Sequence[JcMambaState]
    ) -> Optional[Tuple[int, Any]]:
        """Put the first of ``choices`` that can be published into the tree
        as a node's mamba value (with the KV before it) and return (seqlen,
        node); None when none can (no free mamba slot)."""
        for state in choices:
            if state.source == "tree":
                return state.seqlen, state.node
            slot = self._jc_take_mamba_slot(req, state)
            if slot is None:
                continue
            if state.seqlen <= req.kv.cache_protected_len:
                node = self.tree_cache.attach_mamba_state(
                    req, seqlen=state.seqlen, mamba_value=slot
                )
                return state.seqlen, node
            self.tree_cache.checkpoint(req, up_to=state.seqlen, mamba_snapshot=slot)
            # A declined insert leaves the protected prefix where it was.
            if req.kv.cache_protected_len == state.seqlen:
                return state.seqlen, req.last_node
        return None

    def _jc_take_mamba_slot(self, req: Req, state: JcMambaState) -> Optional[Any]:
        """A slot (shape [1]) holding ``state`` that the caller owns: the
        history entry itself, a track buffer entry swapped for a fresh slot,
        or a copy of the working slot."""
        pool = self.req_to_token_pool
        if state.source == "ring":
            return pool.jc_mamba_history.take(req.kv.req_pool_idx, state.seqlen)
        new_slot = pool.mamba_allocator.alloc(1)
        if new_slot is None:
            self.tree_cache.evict_for_alloc(EvictParams(num_tokens=0, mamba_num=1))
            new_slot = pool.mamba_allocator.alloc(1)
        if new_slot is None:
            return None
        if state.source == "copy":
            translate = pool.translate_mamba_indices
            pool.mamba_pool.copy_from(
                translate(req.kv.mamba_pool_idx.unsqueeze(0)), translate(new_slot)
            )
            return new_slot
        if state.track_idx == req.kv.mamba_last_track_idx:
            req.kv.mamba_last_track_seqlen = None
        else:
            req.kv.mamba_prev_track_seqlen = None
        return swap_track_slot(
            pool=pool, req=req, idx=state.track_idx, new_slot=new_slot
        )

    def _jc_mamba_history_slots(self) -> int:
        if not self.jc_hybrid:
            return 0
        return self.req_to_token_pool.jc_mamba_history.num_slots

    @staticmethod
    def _jc_no_state_message(rid: str, pos: int) -> str:
        return (
            f"no saved recurrent (mamba) state of request {rid} at or before "
            f"position {pos}; refusing rather than recompute it from the start"
        )

    def unpin_request(self, recv_req: UnpinReqInput):
        if not self.enable_joint_checkpoint:
            return UnpinReqOutput(
                success=False, message="--enable-kv-operations is not set"
            )
        if self.jc_hybrid:
            self._jc_cancel_mamba_capture(recv_req.rid)
        # A client without the field (or an older caller) never releases.
        release = bool(getattr(recv_req, "release", False))
        pin = self.pin_table.pop(recv_req.rid, None)
        if pin is None:
            # Never pinned, already unpinned, expired, degraded, or dropped by
            # flush_cache: the hold is gone either way, which is what unpin
            # asks for.
            degraded = self.jc_degraded_pins.pop(recv_req.rid, None)
            if degraded is not None:
                out = UnpinReqOutput(
                    success=True,
                    message=(
                        f"request {recv_req.rid} was not pinned "
                        f"(degraded under "
                        f"{'memory' if degraded.degraded_by_memory else 'pin'} "
                        f"pressure)"
                    ),
                )
                if release:
                    self._jc_release_path(recv_req.rid, degraded, out)
                return out
            expired = self.jc_expired_pins.pop(recv_req.rid, None)
            if expired is not None:
                # Its TTL ran out before the client unpinned: the lock is gone,
                # the dead path may still be freed.
                out = UnpinReqOutput(
                    success=True,
                    message=f"request {recv_req.rid} was not pinned (expired)",
                )
                if release:
                    self._jc_release_path(recv_req.rid, expired, out)
                return out
            return UnpinReqOutput(
                success=True, message=f"request {recv_req.rid} was not pinned"
            )
        self.tree_cache.unlock(pin.lock)
        logger.info(f"joint-checkpoint: unpinned rid={recv_req.rid}")
        out = UnpinReqOutput(success=True)
        if release and pin.successor_of is None:
            self._jc_release_path(recv_req.rid, pin, out)
        return out

    def _jc_release_path(self, rid: str, pin: JcPin, out: UnpinReqOutput) -> None:
        """/unpin_request release: the client declares ``rid``'s KV dead, so
        once its hold is gone the tail of its recorded path nothing else holds
        or continues is freed from the tree now
        (UnifiedRadixCache.jc_release_exclusive_tail). A degraded hold's path
        is matched again first (eviction may have taken its tail), and a live
        one's too: a node split since the hold was taken leaves the hold's id on
        part of the path only."""
        if pin.key is None:
            out.message = f"request {rid} has no recorded path; nothing released"
            return
        match = self.tree_cache.match_prefix(MatchPrefixParams(key=pin.key))
        release = getattr(self.tree_cache, "jc_release_exclusive_tail", None)
        if release is None:
            if match.device_prefix_len > 0:
                out.message = "release needs the unified radix cache; nothing released"
            return
        # With a host tier the tail may be host-only by now: start from the
        # deepest node on either tier.
        node = self.tree_cache.jc_release_anchor(match)
        if node is None:
            return
        freed, why = release(node)
        out.released_tokens = freed
        if why is not None:
            out.message = f"nothing released: {why}"
        self.jc_released_tokens_total += freed
        logger.info(
            f"joint-checkpoint: released rid={rid} freed={freed} "
            f"(path len {pin.pinned_len}) released_tokens_total="
            f"{self.jc_released_tokens_total}"
        )

    def _jc_pinned_tokens_total(
        self,
        *,
        exclude: AbstractSet[str] = frozenset(),
        extra_node: Any = None,
        free: Optional[AbstractSet[Any]] = None,
    ) -> int:
        """Distinct tree tokens the holds keep (the union of their root-to-node
        paths, recomputed from the tree), without the holds of ``exclude`` and
        with a path to ``extra_node`` added. On a hybrid model each distinct
        held node, and the added hold, also weighs one recurrent state
        (jc_mamba_snapshot_tokens). Under --jc-pin-budget exclusive the nodes
        in ``free`` (default _jc_free_nodes: held by in-flight requests) do
        not count: only what pins alone keep resident."""
        nodes = [
            pin.lock.node for rid, pin in self.pin_table.items() if rid not in exclude
        ]
        snapshots = len(set(nodes)) + (extra_node is not None)
        if extra_node is not None:
            nodes.append(extra_node)
        if free is None:
            free = self._jc_free_nodes()
        spans = self.tree_cache.union_path_spans(nodes)
        return (
            sum(span for node_id, span in spans.items() if node_id not in free)
            + self.jc_mamba_snapshot_tokens * snapshots
        )

    def _jc_inflight_holders(self) -> List[Req]:
        """Requests that hold their own tree lock: running (and the batch in
        flight), the chunked request and paused ones."""
        reqs = set(self.collect_inflight_reqs())
        reqs.update(self.paused_reqs.values())
        if self.chunked_req is not None:
            reqs.add(self.chunked_req)
        return [
            req
            for req in reqs
            if not req.finished()
            and req.kv.holds_kv
            and req.last_node is not None
            and not is_virtual_node(req.last_node)
        ]

    def _jc_free_nodes(self, holders: Optional[List[Req]] = None) -> AbstractSet[Any]:
        """--jc-pin-budget exclusive: the tree nodes on the paths in-flight
        requests lock themselves, which the pin cap does not count (they stay
        resident without the pins). Empty under --jc-pin-budget distinct."""
        if self.jc_pin_budget not in ("exclusive", "turnover"):
            return frozenset()
        if holders is None:
            holders = self._jc_inflight_holders()
        return frozenset(
            self.tree_cache.union_path_spans([req.last_node for req in holders])
        )

    def _jc_valve_order(self, rids: Sequence[str]) -> List[str]:
        """Degradation order of the pressure valve: --jc-pin-overflow
        next-use and expected-use, the pin expected to be used latest first
        (_jc_pin_use_at); otherwise the least recently pinned or renewed
        first."""
        if self.jc_pin_overflow == "lru":
            return sorted(rids, key=lambda r: self.pin_table[r].pinned_at)
        now = time.monotonic()
        return sorted(
            rids,
            key=lambda r: (
                -self._jc_pin_use_at(self.pin_table[r], now),
                self.pin_table[r].pinned_at,
            ),
        )

    def _jc_enforce_pin_cap(self) -> None:
        """--jc-pin-budget exclusive, once per scheduling step and before every
        new hold is judged (_jc_make_room): when the set of
        in-flight requests changed (one finished, so the pins on its path now
        keep that path alone), degrade pins in valve order until the cap
        holds again. Truncate holds are never degraded. --jc-pin-budget
        turnover has its own check (_jc_enforce_turnover)."""
        if self.jc_pin_budget == "turnover":
            self._jc_enforce_turnover()
            return
        if (
            self.jc_pin_budget != "exclusive"
            or self.jc_pin_max_ratio <= 0
            or not self.pin_table
        ):
            return
        holders = self._jc_inflight_holders()
        seen = frozenset(req.rid for req in holders)
        if seen == self._jc_inflight_seen:
            return
        self._jc_inflight_seen = seen
        free = self._jc_free_nodes(holders)
        limit = int(self.jc_pin_max_ratio * self.max_total_num_tokens)
        held = self._jc_pinned_tokens_total(free=free)
        if held <= limit:
            return
        candidates = self._jc_valve_order(
            [rid for rid, pin in self.pin_table.items() if pin.successor_of is None]
        )

        def fits(degraded: AbstractSet[str]) -> bool:
            return self._jc_pinned_tokens_total(exclude=degraded, free=free) <= limit

        victims = select_pins_to_degrade(candidates=candidates, fits=fits)
        if victims is None:
            victims = list(candidates)
        for victim in victims:
            self._jc_degrade_pin(victim)
        logger.info(
            f"joint-checkpoint: pin cap re-checked after the in-flight requests "
            f"changed: {held} exclusive pinned tokens > limit {limit}; "
            f"degraded={victims}"
        )

    def _jc_enforce_turnover(self) -> None:
        """--jc-pin-budget turnover, at most every JC_TURNOVER_CHECK_S: judge
        the pins, and those this check released earlier, against the pool's
        recent eviction rate (select_pins_beyond_turnover). A pin the pool
        cannot keep until its expected use is degraded: its KV stays in the
        tree in least-recently-used order, so it costs no request a wait
        and no valve run. A released pin the pool can keep now (its use has
        come nearer, or the pool turns over more slowly) is locked again
        (_jc_relock_released). Truncate holds are never degraded."""
        now = time.monotonic()
        self.jc_turnover.observe(
            now=now, evicted_total=self.tree_cache.evicted_tokens_total
        )
        released = {
            rid: pin
            for rid, pin in self.jc_degraded_pins.items()
            if pin.released_by_turnover and now < pin.expires_at
        }
        if (
            not (self.pin_table or released)
            or now - self._jc_turnover_checked_at < self.JC_TURNOVER_CHECK_S
        ):
            return
        self._jc_turnover_checked_at = now
        rate = self.jc_turnover.rate()
        if rate <= 0:
            return
        free = self._jc_free_nodes()
        use_at = {
            rid: self._jc_pin_use_at(pin, now)
            for rid, pin in self.pin_table.items()
            if pin.successor_of is None
        }
        use_at.update(
            {rid: self._jc_pin_use_at(pin, now) for rid, pin in released.items()}
        )
        # A released pin counts with its whole length, as if locked again.
        dropped = select_pins_beyond_turnover(
            nearest_first=sorted(use_at, key=use_at.get),
            wait_s=lambda rid: max(use_at[rid] - now, 0.0),
            held_tokens=lambda excluded: self._jc_pinned_tokens_total(
                exclude=excluded, free=free
            )
            + sum(
                pin.pinned_len for rid, pin in released.items() if rid not in excluded
            ),
            idle_tokens=self._jc_idle_tokens(),
            rate=rate,
        )
        for rid in dropped:
            if rid in released:
                continue
            self._jc_degrade_pin(
                rid,
                why=(
                    "the pool turns over before its expected use "
                    f"({rate:.0f} tokens/s)"
                ),
            )
            self.jc_degraded_pins[rid].released_by_turnover = True
        kept = set(released) - set(dropped)
        for rid in sorted(kept, key=use_at.get):
            self._jc_relock_released(rid, rate=rate)

    def _jc_relock_released(self, rid: str, *, rate: float) -> None:
        """Lock again a pin the turnover check released, now that the pool can
        keep it until its expected use: only while its recorded path is still
        all on the device (matched again: the node it held may have been
        split). One that eviction has reached is not judged again; a renewal
        can still re-pin what is left of it (_jc_repin_degraded). The pin
        keeps its TTL and its expected use."""
        pin = self.jc_degraded_pins[rid]
        pin.released_by_turnover = False
        if pin.key is None:
            return
        length, node = self._jc_prefix_node(pin.key, pin.pinned_len)
        if length < pin.pinned_len:
            return
        lock = self.tree_cache.lock(node)
        if lock is None:
            return
        del self.jc_degraded_pins[rid]
        pin.lock = lock
        pin.degraded_at = None
        self.pin_table[rid] = pin
        self.jc_pins_relocked_total += 1
        now = time.monotonic()
        logger.info(
            f"joint-checkpoint: locked again pin rid={rid} len={pin.pinned_len} "
            f"({self._jc_hint_text(pin, now)}), the pool can keep it until its "
            f"expected use ({rate:.0f} tokens/s)"
        )

    def _jc_pinned_tokens_sum(self) -> int:
        """Sum of pinned_len over the holds (a shared prefix once per hold)."""
        return sum(pin.pinned_len for pin in self.pin_table.values())

    def _jc_expire_pins(self) -> None:
        """Release the /pin_request holds whose TTL has passed, and forget pins
        degraded, or expired, longer ago than any lease could have lasted.

        An expired client pin or pin-on-finish hold is remembered
        (jc_expired_pins, lock gone, at most JC_EXPIRED_PINS_MAX) so that the
        client's /unpin_request release, which may come after the TTL, still
        frees the tail of its path nothing else holds."""
        now = time.monotonic()
        if self.jc_degraded_pins:
            self.jc_degraded_pins = {
                rid: pin
                for rid, pin in self.jc_degraded_pins.items()
                if now - pin.degraded_at < self.jc_pin_max_ttl_s
            }
        if self.jc_expired_pins:
            self.jc_expired_pins = {
                rid: pin
                for rid, pin in self.jc_expired_pins.items()
                if now - pin.expires_at < self.jc_pin_max_ttl_s
            }
        if not self.pin_table:
            return
        expired = [rid for rid, pin in self.pin_table.items() if now >= pin.expires_at]
        for rid in expired:
            pin = self.pin_table.pop(rid)
            self.tree_cache.unlock(pin.lock)
            if pin.successor_of is None and pin.key is not None:
                self.jc_expired_pins[rid] = pin
            logger.info(
                f"joint-checkpoint: pin expired rid={rid} len={pin.pinned_len} "
                f"after {now - pin.pinned_at:.1f}s"
            )
        while len(self.jc_expired_pins) > self.JC_EXPIRED_PINS_MAX:
            del self.jc_expired_pins[next(iter(self.jc_expired_pins))]

    def _jc_on_step(self, running_batch: ScheduleBatch) -> ScheduleBatch:
        """Joint checkpoint bookkeeping run once per scheduling step (from
        get_next_batch_to_run, which the event loop calls every iteration,
        idle or not). Pin expiry runs before, and independent of, pause /
        resume, which is skipped under speculative decoding other than
        NGRAM."""
        self._jc_expire_pins()
        self._jc_enforce_pin_cap()
        if self.jc_hybrid and self.jc_mamba_captures:
            self._jc_resolve_mamba_captures()
        return self._jc_pause_resume(running_batch)

    def _jc_pause_resume(self, running_batch: ScheduleBatch) -> ScheduleBatch:
        """Joint checkpoint P5, run once per scheduling step on the running
        batch (after finished requests are filtered, before prefill admission):

        1. take out the requests that want to pause (manual, or
           len(output_ids) - watermark > lookahead) and park them in
           self.paused_reqs with their KV, tree lock and req_to_token row;
        2. mark requests paused longer than --jc-pause-timeout-s to finish
           with an abort;
        3. put back the requests that no longer want to pause (watermark
           caught up, resumed, finishing) as a decode batch whose next input
           is their last output token.

        Overlap-safe: a request leaves or joins only here, between steps, so
        an in-flight result still lands on a request that is in no batch.

        Under NGRAM every draft is verified in the step that proposed it, so
        between steps a request has no drafted-but-unverified tokens: a pause
        drops its per-rid corpus match state (the shared trie is untouched)
        and the resume batch starts it like a request fresh from prefill
        (_jc_build_ngram_resume_batch). Other speculative algorithms keep
        draft state across steps and are not supported.
        """
        if self._jc_pause_unsupported_spec() is not None:
            return running_batch
        now = time.monotonic()

        to_pause = [req for req in running_batch.reqs if req.jc_wants_pause()]
        if to_pause:
            running_batch.filter_batch(reqs_to_exclude=to_pause)
            running_batch.batch_is_full = False
            if self.spec_algorithm.is_ngram() and self.draft_worker is not None:
                # NGRAMWorker erases match state only for rids missing from
                # its next verify batch; a request resumed before such a step
                # would keep its pre-pause state. Drop it now.
                self.draft_worker.ngram_corpus.erase_match_state(
                    [req.rid for req in to_pause]
                )
            for req in to_pause:
                if req.jc_pause_reason is None:
                    req.jc_pause_reason = "budget"
                req.jc_paused_at = now
                self.paused_reqs[req.rid] = req
                logger.info(
                    f"joint-checkpoint: paused rid={req.rid} "
                    f"reason={req.jc_pause_reason} output_len={len(req.output_ids)} "
                    f"watermark={req.jc_watermark} "
                    f"lookahead={req.sampling_params.lookahead}"
                )

        # Under overlap the result in flight at pause time can finish the
        # request (EOS / length); its KV was released there, so just drop it.
        for rid in [rid for rid, req in self.paused_reqs.items() if req.finished()]:
            del self.paused_reqs[rid]
            logger.info(f"joint-checkpoint: paused rid={rid} finished in flight")

        for req in self.paused_reqs.values():
            if (
                req.to_finish is None
                and now - req.jc_paused_at > self.jc_pause_timeout_s
            ):
                logger.info(
                    f"joint-checkpoint: pause timeout rid={req.rid} "
                    f"after {now - req.jc_paused_at:.1f}s, aborting"
                )
                req.to_finish = FINISH_ABORT(
                    f"Request paused for more than {self.jc_pause_timeout_s}s "
                    f"(joint-checkpoint pause timeout)."
                )

        to_resume = [
            req for req in self.paused_reqs.values() if not req.jc_wants_pause()
        ]
        if to_resume:
            for req in to_resume:
                del self.paused_reqs[req.rid]
                logger.info(
                    f"joint-checkpoint: resumed rid={req.rid} "
                    f"reason={req.jc_pause_reason} output_len={len(req.output_ids)} "
                    f"watermark={req.jc_watermark} "
                    f"paused_for={now - req.jc_paused_at:.3f}s"
                    + (" (finishing)" if req.to_finish is not None else "")
                )
                req.jc_pause_reason = None
                req.jc_paused_at = None
            # A decode batch from requests that already hold their KV; the
            # last output token is relayed as the next input.
            if self.spec_algorithm.is_ngram():
                resume_batch = self._jc_build_ngram_resume_batch(to_resume)
            else:
                resume_batch = self._build_hisparse_decode_batch(to_resume)
            # The builder leaves the per-request lists unset; shape them like
            # prepare_for_extend does so merge_batch / filter_batch stay
            # aligned with reqs when this batch merges with a prefill batch
            # (or a prefill batch later merges into it).
            resume_batch.multimodal_inputs = [r.multimodal_inputs for r in to_resume]
            if resume_batch.return_logprob:
                resume_batch.token_ids_logprobs = [
                    r.logprob.token_ids_logprob for r in to_resume
                ]
            if running_batch.is_empty():
                running_batch = resume_batch
            else:
                running_batch.merge_batch(resume_batch)
            running_batch.batch_is_full = False
        return running_batch

    def _jc_pause_unsupported_spec(self) -> Optional[str]:
        """Name of the speculative algorithm that rules out P5 pause/resume,
        or None (no speculative decoding, or NGRAM)."""
        if self.spec_algorithm.is_none() or self.spec_algorithm.is_ngram():
            return None
        return self.spec_algorithm.name

    def _jc_build_ngram_resume_batch(self, reqs: List[Req]) -> ScheduleBatch:
        """The resume batch under NGRAM: what _build_hisparse_decode_batch
        builds, with the spec input an NGRAM request carries from its extend
        step into its first decode (NGRAMWorker.forward_batch_generation,
        non-verify branch; relayed like _relay_forward_payload does), except
        that no accepted tokens are pending: a resumed request's output_ids
        already holds every token, so draft prep splices nothing and the
        corpus re-matches from the request's tail. The builder itself is not
        usable here: it relays a bonus token and an EAGLE-only staged input.

        seq_lens is input + output - 1 (the last output token, the next
        verify's root, has no KV yet), as after any NGRAM step. Under overlap
        the verify reads seq_lens from the future map row, last published by
        the step the request ran before pausing, which equals it."""
        from sglang.srt.speculative.ngram_info import NgramVerifyInput

        device = self.device
        batch = ScheduleBatch.init_new(
            reqs=reqs,
            req_to_token_pool=self.req_to_token_pool,
            token_to_kv_pool_allocator=self.token_to_kv_pool_allocator,
            tree_cache=self.tree_cache,
            model_config=self.model_config,
            enable_overlap=self.enable_overlap,
            spec_algorithm=self.spec_algorithm,
        )
        rows = [r.kv.req_pool_idx for r in reqs]
        batch.req_pool_indices = torch.tensor(rows, dtype=torch.int64, device=device)
        batch.req_pool_indices_cpu = torch.tensor(rows, dtype=torch.int64)
        seq_lens = [len(r.origin_input_ids) + len(r.output_ids) - 1 for r in reqs]
        batch.seq_lens = torch.tensor(seq_lens, dtype=torch.int64, device=device)
        batch.seq_lens_cpu = torch.tensor(seq_lens, dtype=torch.int64)
        batch.orig_seq_lens = torch.tensor(seq_lens, dtype=torch.int32, device=device)
        batch.seq_lens_sum = sum(seq_lens)
        batch.input_ids = None

        draft_token_num = get_spec().speculative_num_draft_tokens
        spec_info = NgramVerifyInput(
            draft_token_num=draft_token_num,
            new_seq_lens=batch.seq_lens.clone(),
            accept_tokens=torch.zeros(
                len(reqs) * draft_token_num, dtype=torch.int32, device=device
            ),
            accept_lens=torch.zeros(len(reqs), dtype=torch.int32, device=device),
        )
        if self.enable_overlap:
            # Overwrites the rows' relay left from the step before the pause,
            # whose tokens are in output_ids by now.
            self.future_map.stash(
                batch.req_pool_indices, RelayPayload.from_ngram(spec_info)
            )
            spec_info.future_indices = batch.req_pool_indices
        batch.spec_info = spec_info

        if batch.return_logprob:
            batch.top_logprobs_nums = [r.logprob.top_logprobs_num for r in reqs]
            batch.token_ids_logprobs = [list(r.origin_input_ids) for r in reqs]
        batch.sampling_info = SamplingBatchInfo.from_schedule_batch(
            batch, self.model_config.vocab_size
        )
        return batch

    def _jc_control_req(self, rid: str):
        """(req, error) for the P5 control messages."""
        if not self.enable_joint_checkpoint:
            return None, "--enable-kv-operations is not set"
        if (algo := self._jc_pause_unsupported_spec()) is not None:
            return None, (
                f"pause/resume is not supported with speculative algorithm "
                f"{algo} (only NGRAM)"
            )
        req = self._find_inflight_req(rid)
        if req is None or req.finished() or not req.kv.holds_kv:
            return None, f"request {rid} is not running"
        if req.to_finish is not None:
            return None, f"request {rid} is finishing"
        return req, ""

    def pause_request(self, recv_req: PauseReqInput):
        """Joint checkpoint P5: the request sits out decode from the next
        scheduling step until resume_request (the budget cannot resume it)."""
        req, err = self._jc_control_req(recv_req.rid)
        if req is None:
            return PauseReqOutput(success=False, message=err)
        req.jc_pause_reason = "manual"
        return PauseReqOutput(
            success=True,
            output_len=len(req.output_ids),
            paused=req.rid in self.paused_reqs,
        )

    def resume_request(self, recv_req: ResumeReqInput):
        """Joint checkpoint P5: clear the pause; the request rejoins the decode
        batch at the next scheduling step unless its lookahead budget is still
        exceeded (then the watermark has to move first)."""
        req, err = self._jc_control_req(recv_req.rid)
        if req is None:
            return ResumeReqOutput(success=False, message=err)
        # Clears a manual pause; a budget pause only lifts with the watermark.
        over = req.jc_over_budget()
        req.jc_pause_reason = "budget" if over else None
        message = "still over the lookahead budget" if over else ""
        return ResumeReqOutput(
            success=True,
            output_len=len(req.output_ids),
            paused=req.rid in self.paused_reqs,
            message=message,
        )

    def watermark_request(self, recv_req: WatermarkReqInput):
        """Joint checkpoint P5: the consumer has read ``watermark`` output
        tokens. Monotonic and clamped to the output length."""
        req, err = self._jc_control_req(recv_req.rid)
        if req is None:
            return WatermarkReqOutput(success=False, message=err)
        req.jc_watermark = max(
            req.jc_watermark, min(int(recv_req.watermark), len(req.output_ids))
        )
        return WatermarkReqOutput(
            success=True,
            output_len=len(req.output_ids),
            paused=req.rid in self.paused_reqs,
        )

    def set_priority(self, recv_req: SetPriorityReqInput):
        """Joint checkpoint P4: change ``req.priority`` of a waiting, running,
        chunked or paused request. Scheduling reads the field directly, so
        the waiting-queue sort and preempt_to_schedule see the new value from
        the next step. Tree eviction priority: a raise is applied now to the
        nodes on the request's cached path (monotone, like insert); a lower
        value is not written to existing nodes, which other requests may
        share, and only reaches nodes written by later checkpoint/insert."""
        if not self.enable_joint_checkpoint:
            return SetPriorityReqOutput(
                success=False, message="--enable-kv-operations is not set"
            )
        if not self.enable_priority_scheduling:
            return SetPriorityReqOutput(
                success=False, message="--enable-priority-scheduling is not set"
            )
        rid = recv_req.rid
        req = self._find_inflight_req(rid)
        if req is None:
            req = next((r for r in self.waiting_queue if r.rid == rid), None)
        if req is None or req.finished():
            return SetPriorityReqOutput(
                success=False, message=f"request {rid} is not waiting or running"
            )
        old_priority = req.priority
        new_priority = int(recv_req.priority)
        req.priority = new_priority

        message = ""
        if old_priority is not None and new_priority < old_priority:
            message = (
                "lowered: existing tree nodes keep their priority; the new value "
                "applies to nodes written by later checkpoint/insert"
            )
        elif req.kv.holds_kv and req.last_node is not None:
            raised = getattr(self.tree_cache, "raise_path_priority", None)
            if raised is not None and raised(req.last_node, new_priority):
                message = "raised on the request's cached path"
            else:
                message = (
                    "tree node priority not updated in place; the new value "
                    "applies to nodes written by later checkpoint/insert"
                )
        logger.info(
            f"joint-checkpoint: set_priority rid={rid} "
            f"{old_priority} -> {new_priority} ({message or 'not in tree yet'})"
        )
        return SetPriorityReqOutput(
            success=True,
            old_priority=old_priority,
            new_priority=new_priority,
            message=message,
        )

    def maybe_sleep_on_idle(self):
        if self.idle_sleeper is not None:
            self.idle_sleeper.maybe_sleep()

    def handle_freeze_gc(self, recv_req: FreezeGCReq):
        """Handle freeze_gc request: freeze scheduler's GC and forward to detokenizer."""
        freeze_gc("Scheduler", recv_req.gc_threshold)
        self.ipc_channels.send_to_detokenizer.send_output(recv_req, recv_req)
        return None

    def handle_shutdown(self, recv_req: ShutdownReq):
        # Break the event loop; the finally in run_scheduler_process releases resources.
        self.gracefully_exit = True
        return None

    def configure_logging(self, recv_req: ConfigureLoggingReq):
        if recv_req.log_level is not None:
            logging.getLogger().setLevel(recv_req.log_level.upper())
        self.ipc_channels.send_to_detokenizer.send_output(recv_req, recv_req)

    def handle_dumper_control(self, recv_req: DumperControlReqInput):
        from sglang.srt.debug_utils.dumper import dumper

        try:
            response: list = []
            if (
                not torch.distributed.is_initialized()
                or torch.distributed.get_rank() == 0
            ):
                response = dumper._http_manager.handle_request(
                    method=recv_req.method, body=recv_req.body
                )
            self.ipc_channels.send_to_tokenizer.send_output(
                DumperControlReqOutput(success=True, response=response), recv_req
            )
        except Exception as e:
            print(f"[Scheduler] handle_dumper_control error: {e}", flush=True)
            self.ipc_channels.send_to_tokenizer.send_output(
                DumperControlReqOutput(success=False, response=[], error=str(e)),
                recv_req,
            )

    # placeholder for override
    def update_cache_from_scheduler(
        self, schedule_batch: ScheduleBatch, batch_result: GenerationBatchResult
    ):
        pass


def dispatch_event_loop(scheduler: Scheduler):
    if scheduler.server_args.enable_pd_role_switch:
        return role_switch.run_event_loop_supervisor(
            scheduler,
            _dispatch_event_loop_once,
        )
    return _dispatch_event_loop_once(scheduler)


def _dispatch_event_loop_once(scheduler: Scheduler):
    # A PD role switch can select a different loop on the same scheduler.
    scheduler.enable_continuous_input_polling = False
    scheduler.enable_skip_finishing_decode = False
    disaggregation_mode: DisaggregationMode = scheduler.disaggregation_mode
    if disaggregation_mode == DisaggregationMode.NULL:
        if scheduler.enable_pdmux:
            scheduler.event_loop_pdmux()
        elif get_parallel().pp_size > 1:
            scheduler.event_loop_pp()
        elif scheduler.enable_overlap_mlx:
            scheduler.event_loop_overlap_mlx()
        elif scheduler.enable_overlap:
            scheduler.event_loop_overlap()
        else:
            scheduler.event_loop_normal()
    elif disaggregation_mode == DisaggregationMode.PREFILL:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_prefill()
        elif scheduler.enable_overlap:
            scheduler.event_loop_overlap_disagg_prefill()
        else:
            scheduler.event_loop_normal_disagg_prefill()
    elif disaggregation_mode == DisaggregationMode.DECODE:
        if get_parallel().pp_size > 1:
            scheduler.event_loop_pp_disagg_decode()
        elif scheduler.enable_overlap:
            scheduler.event_loop_overlap_disagg_decode()
        else:
            scheduler.event_loop_normal_disagg_decode()


def resolve_spawn_dp_rank(dp_rank: Optional[int]) -> Optional[int]:
    """Resolve the launcher DP rank, falling back to ``SGLANG_DP_RANK``."""
    if dp_rank is None and "SGLANG_DP_RANK" in os.environ:
        return int(os.environ["SGLANG_DP_RANK"])
    return dp_rank


def configure_scheduler_process(
    server_args: ServerArgs,
    gpu_id: int,
    display_tp_rank: Optional[int] = None,
    display_dp_rank: Optional[int] = None,
    display_moe_ep_rank: Optional[int] = None,
) -> None:
    """Configure scheduler worker logging and process title.

    Runs after `publish`, so every rank it labels the process with comes from
    the context. display_* ranks are cosmetic; runtime ranks stay local.
    """
    kill_itself_when_parent_died()

    # Generate the logger prefix
    parallel = get_parallel()
    shown_dp = display_dp_rank if display_dp_rank is not None else parallel.dp_rank
    shown_tp = display_tp_rank if display_tp_rank is not None else parallel.tp_rank
    shown_moe_ep = (
        display_moe_ep_rank if display_moe_ep_rank is not None else parallel.moe_ep_rank
    )

    prefix = ""
    if shown_dp is not None:
        prefix += f" DP{shown_dp}"
    if parallel.pp_size > 1:
        prefix += f" PP{parallel.pp_rank}"
    if parallel.attn_cp_size > 1:
        prefix += f" ATTN_CP{parallel.attn_cp_rank}"
    if parallel.moe_dp_size > 1:
        prefix += f" MOE_DP{parallel.moe_dp_rank}"
    if parallel.tp_size > 1:
        prefix += f" TP{shown_tp}"
    if parallel.ep_size > 1:
        prefix += f" EP{shown_moe_ep}"

    # Config the process
    setproctitle.setproctitle(f"sglang::scheduler{prefix.replace(' ', '_')}")
    faulthandler.enable()

    # Configure the logger
    configure_logger(server_args, prefix=prefix)
    suppress_other_loggers()

    # Set cpu affinity to this gpu process
    if envs.SGLANG_SET_CPU_AFFINITY.get():
        set_gpu_proc_affinity(gpu_id)
    if not envs.SGLANG_NUMA_BIND_V2.get():
        numa_node = get_numa_node_if_available(server_args, gpu_id)
        if numa_node is not None:
            numa_bind_to_node(numa_node)


def run_scheduler_process(
    server_args: ServerArgs,
    port_args: PortArgs,
    gpu_id: int,
    tp_rank: int,
    pp_rank: int,
    dp_rank: Optional[int],
    pipe_writer,
    display_tp_rank: Optional[int] = None,
    display_dp_rank: Optional[int] = None,
    display_moe_ep_rank: Optional[int] = None,
):
    # Load plugins so hooks can override Scheduler and its dependencies.
    load_plugins()
    dp_rank = resolve_spawn_dp_rank(dp_rank)
    # Placement is needed before publish(): TP/PP select a WORLD rank;
    # ordinary DP replicas have separate WORLDs and need an explicit DP rank.
    publish(
        server_args,
        role="scheduler",
        ranks=SpawnRanks(
            world_rank=spawn_world_rank(server_args, tp_rank=tp_rank, pp_rank=pp_rank),
            dp_rank=dp_rank,
            gpu_id=gpu_id,
        ),
    )
    configure_scheduler_process(
        server_args,
        gpu_id,
        display_tp_rank=display_tp_rank,
        display_dp_rank=display_dp_rank,
        display_moe_ep_rank=display_moe_ep_rank,
    )
    parent_process = psutil.Process().parent()

    # Set up tracing
    if get_observability().enable_trace:
        process_tracing_init(
            get_observability().otlp_traces_endpoint,
            get_observability().otlp_service_name,
            trace_modules=get_observability().trace_modules,
        )
        thread_label = "Scheduler"
        if get_disagg().disaggregation_mode == "prefill":
            thread_label = "Prefill Scheduler"
        elif get_disagg().disaggregation_mode == "decode":
            thread_label = "Decode Scheduler"
        trace_set_thread_info(thread_label, tp_rank, dp_rank, pp_rank)

    # Create a scheduler and run the event loop
    scheduler = None
    try:
        scheduler = Scheduler(server_args, port_args)

        # Send initialization info back to the parent process
        pipe_writer.send(scheduler.get_init_info())

        # Run the event loop (blocks until a ShutdownReq sets gracefully_exit)
        scheduler.run_event_loop()

    except Exception:
        traceback = get_exception_traceback()
        logger.error(f"Scheduler hit an exception: {traceback}")
        parent_process.send_signal(signal.SIGQUIT)
        # Opt-in: SIGKILL the pgroup so sibling ranks don't spew thousands
        # of NCCL/TCPStore tracebacks before they finally die.
        if envs.SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION.get():
            try:
                os.killpg(os.getpgrp(), signal.SIGKILL)
            except Exception:
                pass
    finally:
        if scheduler is not None:
            # FPM has a background ZMQ publisher thread that needs explicit
            # teardown to flush queued metrics and close the socket cleanly.
            scheduler.metrics_reporter._shutdown_fpm()
            # Stop the async D2H copy worker thread if any.
            if scheduler.async_d2h_worker is not None:
                scheduler.async_d2h_worker.shutdown()
                scheduler.async_d2h_worker = None
            # Graceful path only: on the exception path the GPU may be wedged
            # and the synchronize() in destroy() could itself hang.
            if scheduler.gracefully_exit:
                scheduler.release_host_resources()
                # Last: anything above may still need a working communicator.
                abort_distributed_environment()


def _make_abort_req(
    req: Req, finished_reason: Optional[FinishReasonDict] = None
) -> AbortReq:
    return AbortReq(
        rid=req.rid,
        finished_reason=finished_reason,
        weight_versions=compute_weight_version_spans(
            req.weight_version_events,
            current_version=get_serving().weight_version,
            num_output_tokens=len(req.output_ids),
        ),
    )
