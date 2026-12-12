"""Elastic execution primitives for Libra-style hybrid workers."""

try:
    from .hybrid_pool import (
        ElasticHybridPool,
        ElasticWorker,
        GradientCommunicationDomains,
        GradientPayload,
        InterReplicaGradientDomain,
        JoinHandle,
        ReplicaJoinHandle,
        JoinCancelledError,
        JoinState,
        ReplicaRole,
        TorchDistributedRDMATransport,
    )
    _HYBRID_POOL_EXPORTS = [
        "ElasticHybridPool",
        "ElasticWorker",
        "GradientCommunicationDomains",
        "GradientPayload",
        "InterReplicaGradientDomain",
        "JoinHandle",
        "ReplicaJoinHandle",
        "JoinCancelledError",
        "JoinState",
        "ReplicaRole",
        "TorchDistributedRDMATransport",
    ]
except ModuleNotFoundError as exc:  # pragma: no cover - local dev without torch
    if exc.name != "torch":
        raise
    _HYBRID_POOL_EXPORTS = []

from .pipeline_slack import (
    PendingTier2Rebuild,
    PipelineSlackDetector,
    SlackWindowObservation,
    Tier2SlackRebuildController,
)
from .runtime_executor import (
    ManagedRolloutProcess,
    RuntimeElasticExecutor,
    RuntimeReconfigurationResult,
)
try:
    from .gradient_ipc import (
        ElasticGradientClient,
        ElasticGradientServer,
        GradientEndpoint,
        GradientUpdate,
    )
    _GRADIENT_IPC_EXPORTS = [
        "ElasticGradientClient",
        "ElasticGradientServer",
        "GradientEndpoint",
        "GradientUpdate",
    ]
except ModuleNotFoundError as exc:  # pragma: no cover - local dev without torch
    if exc.name != "torch":
        raise
    _GRADIENT_IPC_EXPORTS = []
try:
    from .native_rdma import (
        NativeRDMAConfig,
        NativeRDMAError,
        NativeRDMAFileTransfer,
        NativeRDMAGradientClient,
        NativeRDMAGradientServer,
    )
    _NATIVE_RDMA_EXPORTS = [
        "NativeRDMAConfig",
        "NativeRDMAError",
        "NativeRDMAFileTransfer",
        "NativeRDMAGradientClient",
        "NativeRDMAGradientServer",
    ]
except ModuleNotFoundError as exc:  # pragma: no cover - local dev without torch
    if exc.name != "torch":
        raise
    _NATIVE_RDMA_EXPORTS = []

try:
    from .ring_kernel_ops import (
        HostPinnedRingDescriptor,
        RingKernelAbortedError,
        RingKernelTimeoutError,
        RingTopologyView,
        TwoSMRingKernelExecutor,
    )
    from .consensus_control_plane import (
        ReplicaControlAgent,
        RingConsensusService,
        RingMemberEndpoint,
        RingRoutingSnapshot,
    )
    from .decoupled_ring_transport import (
        DecoupledRingAllReduceTransport,
        LibIbverbsRuntime,
        RingPeerChannelServer,
    )
    from .state_transfer import (
        AsyncSnapshotManager,
        DonorLoadBalancer,
        LiveStateServer,
        assign_load_balanced_donor_lanes,
        get_last_receive_stats,
        query_donor_load,
        receive_live_state,
        receive_live_state_load_balanced,
    )
    _DECOUPLED_RING_EXPORTS = [
        "HostPinnedRingDescriptor",
        "RingKernelAbortedError",
        "RingKernelTimeoutError",
        "RingTopologyView",
        "TwoSMRingKernelExecutor",
        "ReplicaControlAgent",
        "RingConsensusService",
        "RingMemberEndpoint",
        "RingRoutingSnapshot",
        "DecoupledRingAllReduceTransport",
        "LibIbverbsRuntime",
        "RingPeerChannelServer",
        "AsyncSnapshotManager",
        "DonorLoadBalancer",
        "LiveStateServer",
        "assign_load_balanced_donor_lanes",
        "get_last_receive_stats",
        "query_donor_load",
        "receive_live_state",
        "receive_live_state_load_balanced",
    ]
except ModuleNotFoundError as exc:  # pragma: no cover - local dev without torch
    if exc.name != "torch":
        raise
    _DECOUPLED_RING_EXPORTS = []

__all__ = (
    _HYBRID_POOL_EXPORTS
    + _GRADIENT_IPC_EXPORTS
    + [
        "ManagedRolloutProcess",
        "RuntimeElasticExecutor",
        "RuntimeReconfigurationResult",
        "PendingTier2Rebuild",
        "PipelineSlackDetector",
        "SlackWindowObservation",
        "Tier2SlackRebuildController",
    ]
    + _NATIVE_RDMA_EXPORTS
    + _DECOUPLED_RING_EXPORTS
)
