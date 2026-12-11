// Libra 2-SM Decoupled Ring AllReduce CUDA Data-Plane Kernel (§6, Appendix C).
//
// Key design properties:
// 1. Launches strictly on 2 SMs (<<<2, 256, 0, stream>>>) so inter-replica
//    gradient aggregation never starves concurrent forward/backward compute.
// 2. Exploits 128-bit vectorized loads/stores (float4 / uint4) and 4-way
//    instruction-level parallelism (ILP) with register accumulation.
// 3. Busy-polls a host-pinned ready flag (`LIBRA_CTRL_RX_READY_SEQ`) using
//    hardware `%%globaltimer` nanosecond deadlines so a dead or slow RDMA peer
//    triggers a clean software timeout instead of hanging the GPU stream.
// 4. Derives ring topology (`ring_size`, `ring_index`) from CPU-managed
//    host-pinned metadata at launch boundaries, requiring zero NCCL rebuilds.

#include "decoupled_ring_common.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ uint64_t read_globaltimer_ns() {
    uint64_t ns = 0;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(ns));
    return ns;
}

__device__ __forceinline__ int32_t load_host_flag(volatile int32_t* slot) {
    return *slot;
}

__device__ __forceinline__ void store_host_flag(volatile int32_t* slot, int32_t val) {
    __threadfence_system();
    *slot = val;
    __threadfence_system();
}

// Sense-reversing 2-SM grid barrier with abort detection.
// Safe against deadlock because exactly LIBRA_RING_NUM_SMS (2) blocks of 256
// threads are resident simultaneously on any CUDA GPU (>= 2 SMs).
struct GridBarrierState {
    uint32_t count;
    uint32_t sense;
    int32_t stop;
};

__device__ __forceinline__ bool sync_2sm_grid(
    GridBarrierState* barrier,
    uint32_t* local_sense,
    bool local_stop
) {
    __syncthreads();
    if (threadIdx.x == 0) {
        if (local_stop) {
            atomicExch(&barrier->stop, 1);
        }
        uint32_t next_sense = *local_sense ^ 1u;
        uint32_t arrived = atomicAdd(&barrier->count, 1u) + 1u;
        if (arrived == LIBRA_RING_NUM_SMS) {
            barrier->count = 0u;
            __threadfence();
            atomicExch(&barrier->sense, next_sense);
        } else {
            while (atomicAdd(&barrier->sense, 0u) != next_sense) {
                if (atomicAdd(&barrier->stop, 0) != 0) {
                    break;
                }
            }
        }
        *local_sense = next_sense;
    }
    __syncthreads();
    return atomicAdd(&barrier->stop, 0) == 0;
}

__device__ __forceinline__ float4 load_cv_float4(const float4* addr) {
    float4 out;
    asm volatile(
        "ld.global.cv.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(out.x), "=f"(out.y), "=f"(out.z), "=f"(out.w)
        : "l"(addr)
        : "memory"
    );
    return out;
}

__device__ __forceinline__ uint4 load_cv_uint4(const uint4* addr) {
    uint4 out;
    asm volatile(
        "ld.global.cv.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(out.x), "=r"(out.y), "=r"(out.z), "=r"(out.w)
        : "l"(addr)
        : "memory"
    );
    return out;
}

__device__ __forceinline__ float load_cv_f32(const float* addr) {
    return *reinterpret_cast<const volatile float*>(addr);
}

__device__ __forceinline__ uint16_t load_cv_u16(const void* addr) {
    return *reinterpret_cast<const volatile uint16_t*>(addr);
}

// 4-way ILP vectorized copy using 128-bit float4 transactions.
// Uses cache-volatile loads so reads from reusable host-pinned `rx_staging`
// never hit stale GPU L1/L2 lines across ring steps on Hopper/Ampere GPUs.
__device__ __forceinline__ void copy_f32_ilp(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n_elems
) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = LIBRA_RING_NUM_SMS * LIBRA_RING_THREADS_PER_SM;
    const size_t n_vec = n_elems / 4;
    const size_t step = stride * LIBRA_RING_ILP_UNROLL;
    const size_t full_vec = (n_vec / step) * step;
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);

    for (size_t base = 0; base < full_vec; base += step) {
        const size_t idx = base + tid * LIBRA_RING_ILP_UNROLL;
        float4 r0 = load_cv_float4(&src4[idx + 0]);
        float4 r1 = load_cv_float4(&src4[idx + 1]);
        float4 r2 = load_cv_float4(&src4[idx + 2]);
        float4 r3 = load_cv_float4(&src4[idx + 3]);
        dst4[idx + 0] = r0;
        dst4[idx + 1] = r1;
        dst4[idx + 2] = r2;
        dst4[idx + 3] = r3;
    }
    for (size_t v = full_vec + tid; v < n_vec; v += stride) {
        dst4[v] = load_cv_float4(&src4[v]);
    }
    for (size_t i = n_vec * 4 + tid; i < n_elems; i += stride) {
        dst[i] = load_cv_f32(&src[i]);
    }
}

// 4-way ILP vectorized in-register reduction (`dst = (dst + src) * post_scale`).
__device__ __forceinline__ void reduce_add_f32_ilp(
    float* __restrict__ dst,
    const float* __restrict__ src,
    size_t n_elems,
    float post_scale
) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = LIBRA_RING_NUM_SMS * LIBRA_RING_THREADS_PER_SM;
    const size_t n_vec = n_elems / 4;
    const size_t step = stride * LIBRA_RING_ILP_UNROLL;
    const size_t full_vec = (n_vec / step) * step;
    float4* __restrict__ dst4 = reinterpret_cast<float4*>(dst);
    const float4* __restrict__ src4 = reinterpret_cast<const float4*>(src);

    for (size_t base = 0; base < full_vec; base += step) {
        const size_t idx = base + tid * LIBRA_RING_ILP_UNROLL;
        float4 a0 = dst4[idx + 0];
        float4 a1 = dst4[idx + 1];
        float4 a2 = dst4[idx + 2];
        float4 a3 = dst4[idx + 3];

        float4 b0 = load_cv_float4(&src4[idx + 0]);
        float4 b1 = load_cv_float4(&src4[idx + 1]);
        float4 b2 = load_cv_float4(&src4[idx + 2]);
        float4 b3 = load_cv_float4(&src4[idx + 3]);

        a0.x = (a0.x + b0.x) * post_scale;
        a0.y = (a0.y + b0.y) * post_scale;
        a0.z = (a0.z + b0.z) * post_scale;
        a0.w = (a0.w + b0.w) * post_scale;

        a1.x = (a1.x + b1.x) * post_scale;
        a1.y = (a1.y + b1.y) * post_scale;
        a1.z = (a1.z + b1.z) * post_scale;
        a1.w = (a1.w + b1.w) * post_scale;

        a2.x = (a2.x + b2.x) * post_scale;
        a2.y = (a2.y + b2.y) * post_scale;
        a2.z = (a2.z + b2.z) * post_scale;
        a2.w = (a2.w + b2.w) * post_scale;

        a3.x = (a3.x + b3.x) * post_scale;
        a3.y = (a3.y + b3.y) * post_scale;
        a3.z = (a3.z + b3.z) * post_scale;
        a3.w = (a3.w + b3.w) * post_scale;

        dst4[idx + 0] = a0;
        dst4[idx + 1] = a1;
        dst4[idx + 2] = a2;
        dst4[idx + 3] = a3;
    }
    for (size_t v = full_vec + tid; v < n_vec; v += stride) {
        float4 a = dst4[v];
        float4 b = load_cv_float4(&src4[v]);
        a.x = (a.x + b.x) * post_scale;
        a.y = (a.y + b.y) * post_scale;
        a.z = (a.z + b.z) * post_scale;
        a.w = (a.w + b.w) * post_scale;
        dst4[v] = a;
    }
    for (size_t i = n_vec * 4 + tid; i < n_elems; i += stride) {
        dst[i] = (dst[i] + load_cv_f32(&src[i])) * post_scale;
    }
}

template <typename HalfT>
__device__ __forceinline__ float to_f32(HalfT v);

template <>
__device__ __forceinline__ float to_f32<__half>(__half v) {
    return __half2float(v);
}

template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) {
    return __bfloat162float(v);
}

template <typename HalfT>
__device__ __forceinline__ HalfT from_f32(float v);

template <>
__device__ __forceinline__ __half from_f32<__half>(float v) {
    return __float2half(v);
}

template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) {
    return __float2bfloat16(v);
}

template <typename HalfT>
__device__ __forceinline__ void copy_16b_ilp(
    HalfT* __restrict__ dst,
    const HalfT* __restrict__ src,
    size_t n_elems
) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = LIBRA_RING_NUM_SMS * LIBRA_RING_THREADS_PER_SM;
    const size_t n_vec = n_elems / 8;  // 8 * 2B = 16B uint4
    uint4* __restrict__ dst8 = reinterpret_cast<uint4*>(dst);
    const uint4* __restrict__ src8 = reinterpret_cast<const uint4*>(src);
    for (size_t v = tid; v < n_vec; v += stride) {
        dst8[v] = load_cv_uint4(&src8[v]);
    }
    for (size_t i = n_vec * 8 + tid; i < n_elems; i += stride) {
        uint16_t raw = load_cv_u16(&src[i]);
        *reinterpret_cast<uint16_t*>(&dst[i]) = raw;
    }
}

template <typename HalfT>
__device__ __forceinline__ void reduce_add_16b_ilp(
    HalfT* __restrict__ dst,
    const HalfT* __restrict__ src,
    size_t n_elems,
    float post_scale
) {
    const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = LIBRA_RING_NUM_SMS * LIBRA_RING_THREADS_PER_SM;
    const size_t step = stride * LIBRA_RING_ILP_UNROLL;
    const size_t full_elems = (n_elems / step) * step;
    for (size_t base = 0; base < full_elems; base += step) {
        const size_t i = base + tid * LIBRA_RING_ILP_UNROLL;
        #pragma unroll
        for (int u = 0; u < LIBRA_RING_ILP_UNROLL; ++u) {
            uint16_t raw_s = load_cv_u16(&src[i + u]);
            HalfT s_val = *reinterpret_cast<const HalfT*>(&raw_s);
            float acc = (to_f32(dst[i + u]) + to_f32(s_val)) * post_scale;
            dst[i + u] = from_f32<HalfT>(acc);
        }
    }
    for (size_t i = full_elems + tid; i < n_elems; i += stride) {
        uint16_t raw_s = load_cv_u16(&src[i]);
        HalfT s_val = *reinterpret_cast<const HalfT*>(&raw_s);
        float acc = (to_f32(dst[i]) + to_f32(s_val)) * post_scale;
        dst[i] = from_f32<HalfT>(acc);
    }
}

}  // namespace

extern "C" __global__ __launch_bounds__(LIBRA_RING_THREADS_PER_SM, 1)
void libra_2sm_ring_allreduce_kernel(
    void* __restrict__ data_buf,
    void* __restrict__ tx_staging_buf,
    const void* __restrict__ rx_staging_buf,
    volatile int32_t* __restrict__ host_ctrl,
    GridBarrierState* __restrict__ barrier,
    size_t shard_elems,
    int dtype,
    float final_scale,
    uint64_t timeout_ns
) {
    uint32_t local_sense = 0u;
    const int32_t ring_size = load_host_flag(&host_ctrl[LIBRA_CTRL_RING_SIZE]);
    const int32_t ring_idx = load_host_flag(&host_ctrl[LIBRA_CTRL_RING_INDEX]);

    if (ring_size <= 0 || ring_idx < 0 || ring_idx >= ring_size) {
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            store_host_flag(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_INVALID);
        }
        return;
    }

    if (ring_size == 1) {
        if (final_scale != 1.0f && dtype == LIBRA_RING_DTYPE_FLOAT32) {
            float* fdata = reinterpret_cast<float*>(data_buf);
            const size_t tid = blockIdx.x * blockDim.x + threadIdx.x;
            const size_t stride = LIBRA_RING_NUM_SMS * LIBRA_RING_THREADS_PER_SM;
            for (size_t i = tid; i < shard_elems; i += stride) {
                fdata[i] *= final_scale;
            }
        }
        // Flush PCIe writes from all threads across both SMs to host-pinned
        // `tx_staging_buf` before publishing `LIBRA_CTRL_TX_READY_SEQ`.
        __threadfence_system();
        if (!sync_2sm_grid(barrier, &local_sense, false)) {
            return;
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            store_host_flag(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_OK);
        }
        return;
    }

    const int32_t rs_steps = ring_size - 1;
    const int32_t total_steps = 2 * rs_steps;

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

        // 1. Copy outgoing shard into tx_staging_buf using 2 SMs.
        if (dtype == LIBRA_RING_DTYPE_FLOAT32) {
            const float* src = reinterpret_cast<const float*>(data_buf) + static_cast<size_t>(send_shard) * shard_elems;
            float* dst = reinterpret_cast<float*>(tx_staging_buf);
            copy_f32_ilp(dst, src, shard_elems);
        } else if (dtype == LIBRA_RING_DTYPE_FLOAT16) {
            const __half* src = reinterpret_cast<const __half*>(data_buf) + static_cast<size_t>(send_shard) * shard_elems;
            __half* dst = reinterpret_cast<__half*>(tx_staging_buf);
            copy_16b_ilp(dst, src, shard_elems);
        } else {
            const __nv_bfloat16* src = reinterpret_cast<const __nv_bfloat16*>(data_buf) + static_cast<size_t>(send_shard) * shard_elems;
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(tx_staging_buf);
            copy_16b_ilp(dst, src, shard_elems);
        }

        // Flush PCIe writes from all threads across both SMs to host-pinned
        // `tx_staging_buf` before publishing `LIBRA_CTRL_TX_READY_SEQ`.
        __threadfence_system();
        if (!sync_2sm_grid(barrier, &local_sense, false)) {
            return;
        }

        // 2. Signal CPU/RDMA thread that tx_staging is ready, then busy-poll
        //    host-pinned rx_ready flag with software nanosecond timeout.
        bool step_failed = false;
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            store_host_flag(&host_ctrl[LIBRA_CTRL_TX_READY_SEQ], seq);
            const uint64_t start_ns = read_globaltimer_ns();
            while (true) {
                if (load_host_flag(&host_ctrl[LIBRA_CTRL_ABORT_FLAG]) != 0) {
                    store_host_flag(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_ABORTED);
                    step_failed = true;
                    break;
                }
                if (load_host_flag(&host_ctrl[LIBRA_CTRL_RX_READY_SEQ]) >= seq) {
                    __threadfence_system();
                    break;
                }
                if (timeout_ns > 0 && (read_globaltimer_ns() - start_ns) > timeout_ns) {
                    store_host_flag(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_TIMEOUT);
                    step_failed = true;
                    break;
                }
            }
        }

        if (!sync_2sm_grid(barrier, &local_sense, step_failed)) {
            return;
        }

        // 3. Perform in-GPU vectorized register reduction (ReduceScatter) or
        //    vectorized shard placement (AllGather).
        const float step_scale = (is_reduce_scatter && phase_k == rs_steps - 1) ? final_scale : 1.0f;
        if (dtype == LIBRA_RING_DTYPE_FLOAT32) {
            float* dst = reinterpret_cast<float*>(data_buf) + static_cast<size_t>(recv_shard) * shard_elems;
            const float* rx = reinterpret_cast<const float*>(rx_staging_buf);
            if (is_reduce_scatter) {
                reduce_add_f32_ilp(dst, rx, shard_elems, step_scale);
            } else {
                copy_f32_ilp(dst, rx, shard_elems);
            }
        } else if (dtype == LIBRA_RING_DTYPE_FLOAT16) {
            __half* dst = reinterpret_cast<__half*>(data_buf) + static_cast<size_t>(recv_shard) * shard_elems;
            const __half* rx = reinterpret_cast<const __half*>(rx_staging_buf);
            if (is_reduce_scatter) {
                reduce_add_16b_ilp(dst, rx, shard_elems, step_scale);
            } else {
                copy_16b_ilp(dst, rx, shard_elems);
            }
        } else {
            __nv_bfloat16* dst = reinterpret_cast<__nv_bfloat16*>(data_buf) + static_cast<size_t>(recv_shard) * shard_elems;
            const __nv_bfloat16* rx = reinterpret_cast<const __nv_bfloat16*>(rx_staging_buf);
            if (is_reduce_scatter) {
                reduce_add_16b_ilp(dst, rx, shard_elems, step_scale);
            } else {
                copy_16b_ilp(dst, rx, shard_elems);
            }
        }

        // Flush PCIe writes from all threads across both SMs to host-pinned
        // `tx_staging_buf` before publishing `LIBRA_CTRL_TX_READY_SEQ`.
        __threadfence_system();
        if (!sync_2sm_grid(barrier, &local_sense, false)) {
            return;
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) {
            store_host_flag(&host_ctrl[LIBRA_CTRL_COMPLETED_STEP], seq);
        }
    }

    if (blockIdx.x == 0 && threadIdx.x == 0) {
        store_host_flag(&host_ctrl[LIBRA_CTRL_STATUS], LIBRA_RING_STATUS_OK);
    }
}

extern "C" {

size_t libra_ring_barrier_bytes() {
    return sizeof(GridBarrierState);
}

static void* resolve_uva_or_device_ptr(void* ptr) {
    void* dev_ptr = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr, ptr, 0);
    if (err == cudaSuccess && dev_ptr != nullptr) {
        return dev_ptr;
    }
    cudaGetLastError();  // Clear non-sticky invalid-value error if `ptr` is already a device pointer.
    return ptr;
}

int libra_launch_2sm_ring_allreduce_cuda(
    void* data_buf,
    void* tx_staging_buf,
    const void* rx_staging_buf,
    int32_t* host_pinned_ctrl,
    void* device_barrier_buf,
    size_t shard_elems,
    int dtype,
    float final_scale,
    uint64_t timeout_ns,
    void* cuda_stream
) {
    if (!data_buf || !tx_staging_buf || !rx_staging_buf || !host_pinned_ctrl || !device_barrier_buf) {
        return LIBRA_RING_STATUS_INVALID;
    }
    cudaStream_t stream = reinterpret_cast<cudaStream_t>(cuda_stream);
    void* dev_tx = resolve_uva_or_device_ptr(tx_staging_buf);
    const void* dev_rx = resolve_uva_or_device_ptr(const_cast<void*>(rx_staging_buf));
    int32_t* dev_ctrl = reinterpret_cast<int32_t*>(resolve_uva_or_device_ptr(host_pinned_ctrl));

    cudaError_t err = cudaMemsetAsync(device_barrier_buf, 0, sizeof(GridBarrierState), stream);
    if (err != cudaSuccess) {
        return static_cast<int>(err);
    }
    libra_2sm_ring_allreduce_kernel<<<LIBRA_RING_NUM_SMS, LIBRA_RING_THREADS_PER_SM, 0, stream>>>(
        data_buf,
        dev_tx,
        dev_rx,
        dev_ctrl,
        reinterpret_cast<GridBarrierState*>(device_barrier_buf),
        shard_elems,
        dtype,
        final_scale,
        timeout_ns
    );
    err = cudaGetLastError();
    return (err == cudaSuccess) ? 0 : static_cast<int>(err);
}

}  // extern "C"
