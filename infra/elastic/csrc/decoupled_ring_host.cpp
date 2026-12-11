// Portable C++17 host-stream implementation of Libra's 2-SM Decoupled Ring
// AllReduce kernel (Appendix C).
//
// Executes the exact same ReduceScatter + AllGather state machine and
// host-pinned flag busy-polling protocol (`decoupled_ring_common.h`) on an
// asynchronous background stream backed by 2 worker lanes with 4-way ILP
// unrolled vector loops. This enables full native protocol execution and fault-
// injection testing on CPU-only CI runners and developer machines without GPUs,
// while CUDA nodes dispatch `decoupled_ring_kernel.cu` on a non-blocking
// `cudaStream_t`.

#include "decoupled_ring_common.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <future>
#include <thread>

namespace {

inline int32_t atomic_load_slot(volatile int32_t* slot) {
    std::atomic_thread_fence(std::memory_order_acquire);
    int32_t v = *slot;
    std::atomic_thread_fence(std::memory_order_acquire);
    return v;
}

inline void atomic_store_slot(volatile int32_t* slot, int32_t val) {
    std::atomic_thread_fence(std::memory_order_release);
    *slot = val;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

// IEEE-754 float16 <-> float32 conversion helpers for portable CPU support.
inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline uint16_t fp32_to_fp16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) {
            return sign;
        }
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t bits = static_cast<uint32_t>(b) << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(float));
    return out;
}

inline uint16_t fp32_to_bf16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, sizeof(uint32_t));
    uint32_t rounding_bias = 0x00007FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + rounding_bias) >> 16);
}

void copy_range_2lane(
    void* dst_raw,
    const void* src_raw,
    size_t elem_bytes,
    size_t shard_elems
) {
    const size_t total_bytes = shard_elems * elem_bytes;
    const size_t split_bytes = total_bytes / LIBRA_RING_NUM_SMS;
    char* dst = static_cast<char*>(dst_raw);
    const char* src = static_cast<const char*>(src_raw);

    std::thread worker([=]() {
        if (split_bytes > 0) {
            std::memcpy(dst, src, split_bytes);
        }
    });
    if (total_bytes > split_bytes) {
        std::memcpy(dst + split_bytes, src + split_bytes, total_bytes - split_bytes);
    }
    worker.join();
}

void reduce_range_lane(
    void* dst_raw,
    const void* src_raw,
    size_t begin_idx,
    size_t end_idx,
    int dtype,
    float post_scale
) {
    if (dtype == LIBRA_RING_DTYPE_FLOAT32) {
        float* dst = static_cast<float*>(dst_raw);
        const float* src = static_cast<const float*>(src_raw);
        size_t i = begin_idx;
        for (; i + (LIBRA_RING_ILP_UNROLL - 1) < end_idx; i += LIBRA_RING_ILP_UNROLL) {
            float a0 = dst[i + 0], a1 = dst[i + 1], a2 = dst[i + 2], a3 = dst[i + 3];
            float b0 = src[i + 0], b1 = src[i + 1], b2 = src[i + 2], b3 = src[i + 3];
            dst[i + 0] = (a0 + b0) * post_scale;
            dst[i + 1] = (a1 + b1) * post_scale;
            dst[i + 2] = (a2 + b2) * post_scale;
            dst[i + 3] = (a3 + b3) * post_scale;
        }
        for (; i < end_idx; ++i) {
            dst[i] = (dst[i] + src[i]) * post_scale;
        }
    } else if (dtype == LIBRA_RING_DTYPE_FLOAT16) {
        uint16_t* dst = static_cast<uint16_t*>(dst_raw);
        const uint16_t* src = static_cast<const uint16_t*>(src_raw);
        for (size_t i = begin_idx; i < end_idx; ++i) {
            float acc = (fp16_to_fp32(dst[i]) + fp16_to_fp32(src[i])) * post_scale;
            dst[i] = fp32_to_fp16(acc);
        }
    } else {
        uint16_t* dst = static_cast<uint16_t*>(dst_raw);
        const uint16_t* src = static_cast<const uint16_t*>(src_raw);
        for (size_t i = begin_idx; i < end_idx; ++i) {
            float acc = (bf16_to_fp32(dst[i]) + bf16_to_fp32(src[i])) * post_scale;
            dst[i] = fp32_to_bf16(acc);
        }
    }
}

void reduce_range_2lane(
    void* dst_raw,
    const void* src_raw,
    size_t shard_elems,
    int dtype,
    float post_scale
) {
    const size_t mid = shard_elems / LIBRA_RING_NUM_SMS;
    std::thread worker([=]() {
        if (mid > 0) {
            reduce_range_lane(dst_raw, src_raw, 0, mid, dtype, post_scale);
        }
    });
    if (shard_elems > mid) {
        reduce_range_lane(dst_raw, src_raw, mid, shard_elems, dtype, post_scale);
    }
    worker.join();
}

int execute_ring_allreduce_host(
    void* data_buf,
    void* tx_staging_buf,
    const void* rx_staging_buf,
    volatile int32_t* host_ctrl,
    size_t shard_elems,
    int dtype,
    float final_scale,
    uint64_t timeout_ns
) {
    if (!data_buf || !tx_staging_buf || !rx_staging_buf || !host_ctrl) {
        return LIBRA_RING_STATUS_INVALID;
    }
    const size_t elem_bytes = (dtype == LIBRA_RING_DTYPE_FLOAT32) ? 4 : 2;
    const int32_t ring_size = atomic_load_slot(&host_ctrl[LIBRA_CTRL_RING_SIZE]);
    const int32_t ring_idx = atomic_load_slot(&host_ctrl[LIBRA_CTRL_RING_INDEX]);

    if (ring_size <= 0 || ring_idx < 0 || ring_idx >= ring_size) {
        atomic_store_slot(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_INVALID);
        return LIBRA_RING_STATUS_INVALID;
    }

    if (ring_size == 1) {
        if (final_scale != 1.0f && dtype == LIBRA_RING_DTYPE_FLOAT32) {
            float* fdata = static_cast<float*>(data_buf);
            for (size_t i = 0; i < shard_elems; ++i) {
                fdata[i] *= final_scale;
            }
        }
        atomic_store_slot(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_OK);
        return LIBRA_RING_STATUS_OK;
    }

    const int32_t rs_steps = ring_size - 1;
    const int32_t total_steps = 2 * rs_steps;
    char* base_bytes = static_cast<char*>(data_buf);

    for (int32_t step = 0; step < total_steps; ++step) {
        const int32_t seq = step + 1;
        const bool is_reduce_scatter = (step < rs_steps);
        const int32_t phase_k = is_reduce_scatter ? step : (step - rs_steps);

        const int32_t send_shard = is_reduce_scatter
            ? ((ring_idx - phase_k + ring_size) % ring_size)
            : ((ring_idx + 1 - phase_k + ring_size) % ring_size);
        const int32_t recv_shard = is_reduce_scatter
            ? ((ring_idx - phase_k - 1 + 2 * ring_size) % ring_size)
            : ((ring_idx - phase_k + ring_size) % ring_size);

        const void* send_ptr = base_bytes + static_cast<size_t>(send_shard) * shard_elems * elem_bytes;
        void* recv_ptr = base_bytes + static_cast<size_t>(recv_shard) * shard_elems * elem_bytes;

        // 1. 2-lane copy into tx_staging_buf.
        copy_range_2lane(tx_staging_buf, send_ptr, elem_bytes, shard_elems);

        // 2. Publish tx_ready_seq and busy-poll rx_ready_seq with timeout.
        atomic_store_slot(&host_ctrl[LIBRA_CTRL_TX_READY_SEQ], seq);
        const auto start_tp = std::chrono::steady_clock::now();
        uint32_t spin = 0;
        while (true) {
            if (atomic_load_slot(&host_ctrl[LIBRA_CTRL_ABORT_FLAG]) != 0) {
                atomic_store_slot(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_ABORTED);
                return LIBRA_RING_STATUS_ABORTED;
            }
            if (atomic_load_slot(&host_ctrl[LIBRA_CTRL_RX_READY_SEQ]) >= seq) {
                break;
            }
            if (timeout_ns > 0) {
                const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start_tp
                ).count();
                if (static_cast<uint64_t>(elapsed) > timeout_ns) {
                    atomic_store_slot(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_TIMEOUT);
                    return LIBRA_RING_STATUS_TIMEOUT;
                }
            }
            if ((++spin & 0x3FFu) == 0) {
                std::this_thread::yield();
            }
        }

        // 3. 2-lane ILP register reduction or shard copy.
        const float step_scale = (is_reduce_scatter && phase_k == rs_steps - 1) ? final_scale : 1.0f;
        if (is_reduce_scatter) {
            reduce_range_2lane(recv_ptr, rx_staging_buf, shard_elems, dtype, step_scale);
        } else {
            copy_range_2lane(recv_ptr, rx_staging_buf, elem_bytes, shard_elems);
        }

        atomic_store_slot(&host_ctrl[LIBRA_CTRL_COMPLETED_STEP], seq);
    }

    atomic_store_slot(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_OK);
    return LIBRA_RING_STATUS_OK;
}

struct AsyncHostRingStreamHandle {
    std::future<int> future;
};

}  // namespace

extern "C" {

void* libra_launch_2sm_ring_allreduce_host_async(
    void* data_buf,
    void* tx_staging_buf,
    const void* rx_staging_buf,
    int32_t* host_pinned_ctrl,
    size_t shard_elems,
    int dtype,
    float final_scale,
    uint64_t timeout_ns
) {
    auto* handle = new AsyncHostRingStreamHandle();
    handle->future = std::async(
        std::launch::async,
        execute_ring_allreduce_host,
        data_buf,
        tx_staging_buf,
        rx_staging_buf,
        static_cast<volatile int32_t*>(host_pinned_ctrl),
        shard_elems,
        dtype,
        final_scale,
        timeout_ns
    );
    return handle;
}

int libra_wait_ring_allreduce_host(void* raw_handle) {
    if (!raw_handle) {
        return LIBRA_RING_STATUS_INVALID;
    }
    auto* handle = static_cast<AsyncHostRingStreamHandle*>(raw_handle);
    int rc = handle->future.get();
    delete handle;
    return rc;
}

}  // extern "C"
