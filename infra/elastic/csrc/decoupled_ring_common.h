// Shared host-pinned control descriptor layout for Monza's decoupled
// inter-replica Ring AllReduce (Appendix C).
//
// Both the 2-SM CUDA data-plane kernel (decoupled_ring_kernel.cu) and the
// portable C++17 host stream emulator (decoupled_ring_host.cpp) read and write
// this exact int32/int64 slot layout in host-pinned memory, allowing the CPU
// control/RDMA thread to drive ring membership updates and chunk transfers
// asynchronously without rebuilding NCCL communicators.

#ifndef MONZA_DECOUPLED_RING_COMMON_H_
#define MONZA_DECOUPLED_RING_COMMON_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Number of fixed 2-SM cooperative thread blocks used by Monza's data-plane
// kernel (vs. NCCL's >=4 SMs) to avoid SM contention with compute kernels.
#define MONZA_RING_NUM_SMS 2
#define MONZA_RING_THREADS_PER_SM 256
#define MONZA_RING_ILP_UNROLL 4

// Indices into the host-pinned int32 control array (64-byte cacheline padded).
enum LibraRingCtrlSlot {
    // Monotonic step sequence published by the kernel once tx_staging holds
    // the outgoing shard for step `seq` (1 .. 2*(ring_size-1)).
    MONZA_CTRL_TX_READY_SEQ = 0,
    // Monotonic step sequence published by the CPU/RDMA thread once rx_staging
    // holds the incoming shard from `prev_rank` for step `seq`.
    MONZA_CTRL_RX_READY_SEQ = 1,
    // Non-zero when the CPU control plane aborts the in-flight exchange
    // (e.g., peer heartbeat timeout or topology epoch change).
    MONZA_CTRL_ABORT_FLAG = 2,
    // Result status written by the kernel upon completion:
    // 0 = running, 1 = ok, -1 = timeout, -2 = aborted, -3 = invalid args.
    MONZA_CTRL_STATUS = 3,
    // Ring topology metadata refreshed by the CPU control plane at launch
    // boundaries (Appendix C.2 Reason 1 & Reason 2).
    MONZA_CTRL_RING_SIZE = 4,
    MONZA_CTRL_RING_INDEX = 5,
    MONZA_CTRL_PREV_RANK = 6,
    MONZA_CTRL_NEXT_RANK = 7,
    MONZA_CTRL_MEMBERSHIP_EPOCH = 8,
    // Last completed step sequence (diagnostic telemetry).
    MONZA_CTRL_COMPLETED_STEP = 9,
    // Total number of int32 slots required in the host-pinned descriptor.
    MONZA_CTRL_NUM_SLOTS = 16
};

enum LibraRingStatus {
    MONZA_RING_STATUS_RUNNING = 0,
    MONZA_RING_STATUS_OK = 1,
    MONZA_RING_STATUS_TIMEOUT = -1,
    MONZA_RING_STATUS_ABORTED = -2,
    MONZA_RING_STATUS_INVALID = -3
};

enum LibraRingDType {
    MONZA_RING_DTYPE_FLOAT32 = 0,
    MONZA_RING_DTYPE_FLOAT16 = 1,
    MONZA_RING_DTYPE_BFLOAT16 = 2
};

#ifdef __cplusplus
}
#endif

#endif  // MONZA_DECOUPLED_RING_COMMON_H_
