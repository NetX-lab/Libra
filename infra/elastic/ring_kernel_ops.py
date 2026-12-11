"""Native 2-SM Ring AllReduce kernel loader and host-pinned control descriptors.

Wraps the native CUDA data-plane kernel (`csrc/decoupled_ring_kernel.cu`,
launched strictly with `<<<2, 256, 0, stream>>>`) and the portable C++17 host
stream kernel (`csrc/decoupled_ring_host.cpp`), sharing the exact host-pinned
control descriptor protocol defined in `csrc/decoupled_ring_common.h`.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch


# Constants mirrored from `csrc/decoupled_ring_common.h`.
LIBRA_RING_NUM_SMS = 2
LIBRA_RING_THREADS_PER_SM = 256

CTRL_TX_READY_SEQ = 0
CTRL_RX_READY_SEQ = 1
CTRL_ABORT_FLAG = 2
CTRL_STATUS = 3
CTRL_RING_SIZE = 4
CTRL_RING_INDEX = 5
CTRL_PREV_RANK = 6
CTRL_NEXT_RANK = 7
CTRL_MEMBERSHIP_EPOCH = 8
CTRL_COMPLETED_STEP = 9
CTRL_NUM_SLOTS = 16

RING_STATUS_RUNNING = 0
RING_STATUS_OK = 1
RING_STATUS_TIMEOUT = -1
RING_STATUS_ABORTED = -2
RING_STATUS_INVALID = -3

RING_DTYPE_FLOAT32 = 0
RING_DTYPE_FLOAT16 = 1
RING_DTYPE_BFLOAT16 = 2


class RingKernelTimeoutError(TimeoutError):
    """Raised when the 2-SM ring kernel's software timeout expires."""


class RingKernelAbortedError(RuntimeError):
    """Raised when the CPU control plane aborts an in-flight ring kernel."""


def _dtype_code(dtype: torch.dtype) -> int:
    if dtype == torch.float32:
        return RING_DTYPE_FLOAT32
    if dtype == torch.float16:
        return RING_DTYPE_FLOAT16
    if dtype == torch.bfloat16:
        return RING_DTYPE_BFLOAT16
    raise TypeError(f"Unsupported dtype for 2-SM ring kernel: {dtype}")


@dataclass
class RingTopologyView:
    """Snapshot of the active ring topology written into host-pinned metadata."""

    ring_size: int
    ring_index: int
    prev_rank: int
    next_rank: int
    membership_epoch: int


class HostPinnedRingDescriptor:
    """Host-pinned control descriptor polled directly by the 2-SM data-plane kernel.

    Per Appendix C.2 (Reason 1), membership changes only mutate the topology
    fields of this descriptor in CPU pinned memory (a microsecond-scale write)
    at gradient-exchange boundaries without touching GPU communicator state.
    """

    def __init__(self, *, pin_memory: bool | None = None):
        use_pin = torch.cuda.is_available() if pin_memory is None else bool(pin_memory)
        self.tensor = torch.zeros(CTRL_NUM_SLOTS, dtype=torch.int32, device="cpu")
        if use_pin:
            self.tensor = self.tensor.pin_memory()
        self._ptr = ctypes.cast(self.tensor.data_ptr(), ctypes.POINTER(ctypes.c_int32))
        self.update_topology(
            ring_size=1,
            ring_index=0,
            prev_rank=0,
            next_rank=0,
            membership_epoch=0,
        )

    @property
    def data_ptr(self) -> int:
        return int(self.tensor.data_ptr())

    @property
    def c_ptr(self):
        return self._ptr

    def update_topology(
        self,
        *,
        ring_size: int,
        ring_index: int,
        prev_rank: int,
        next_rank: int,
        membership_epoch: int,
    ) -> None:
        if ring_size <= 0 or not (0 <= ring_index < ring_size):
            raise ValueError(f"invalid ring placement: index={ring_index}, size={ring_size}")
        self._ptr[CTRL_RING_SIZE] = int(ring_size)
        self._ptr[CTRL_RING_INDEX] = int(ring_index)
        self._ptr[CTRL_PREV_RANK] = int(prev_rank)
        self._ptr[CTRL_NEXT_RANK] = int(next_rank)
        self._ptr[CTRL_MEMBERSHIP_EPOCH] = int(membership_epoch)

    def topology(self) -> RingTopologyView:
        return RingTopologyView(
            ring_size=int(self._ptr[CTRL_RING_SIZE]),
            ring_index=int(self._ptr[CTRL_RING_INDEX]),
            prev_rank=int(self._ptr[CTRL_PREV_RANK]),
            next_rank=int(self._ptr[CTRL_NEXT_RANK]),
            membership_epoch=int(self._ptr[CTRL_MEMBERSHIP_EPOCH]),
        )

    def reset_for_launch(self) -> None:
        self._ptr[CTRL_TX_READY_SEQ] = 0
        self._ptr[CTRL_RX_READY_SEQ] = 0
        self._ptr[CTRL_ABORT_FLAG] = 0
        self._ptr[CTRL_STATUS] = RING_STATUS_RUNNING
        self._ptr[CTRL_COMPLETED_STEP] = 0

    @property
    def tx_ready_seq(self) -> int:
        return int(self._ptr[CTRL_TX_READY_SEQ])

    @property
    def rx_ready_seq(self) -> int:
        return int(self._ptr[CTRL_RX_READY_SEQ])

    def publish_rx_ready(self, seq: int) -> None:
        self._ptr[CTRL_RX_READY_SEQ] = int(seq)

    def abort(self) -> None:
        self._ptr[CTRL_ABORT_FLAG] = 1

    @property
    def aborted(self) -> bool:
        return int(self._ptr[CTRL_ABORT_FLAG]) != 0

    @property
    def status(self) -> int:
        return int(self._ptr[CTRL_STATUS])

    @property
    def completed_step(self) -> int:
        return int(self._ptr[CTRL_COMPLETED_STEP])


class AsyncRingKernelLaunch(Protocol):
    """Handle representing an in-flight 2-SM ring kernel execution."""

    def wait(self) -> int:
        ...


@dataclass
class _HostLibHandle:
    lib: ctypes.CDLL
    raw_handle: ctypes.c_void_p

    def wait(self) -> int:
        return int(self.lib.libra_wait_ring_allreduce_host(self.raw_handle))


@dataclass
class _CudaStreamHandle:
    stream: "torch.cuda.Stream"
    descriptor: HostPinnedRingDescriptor
    keepalive: tuple[object, ...]

    def wait(self) -> int:
        self.stream.synchronize()
        return self.descriptor.status


@dataclass
class _PythonFallbackHandle:
    thread: threading.Thread
    descriptor: HostPinnedRingDescriptor

    def wait(self) -> int:
        self.thread.join()
        return self.descriptor.status


class _CudaDriver2SMLauncher:
    """Driver-API (`libcuda.so.1`) PTX launcher immune to Toolkit > Driver skew."""

    def __init__(self, libcuda: ctypes.CDLL, ptx_bytes: bytes):
        self.libcuda = libcuda
        self.ptx_bytes = ptx_bytes if ptx_bytes.endswith(b"\x00") else (ptx_bytes + b"\x00")
        self._lock = threading.Lock()
        # Per-device (CUmodule, CUfunction) bound to PyTorch's primary CUcontext.
        self._funcs: dict[int, tuple[ctypes.c_void_p, ctypes.c_void_p]] = {}

        self.libcuda.cuModuleLoadData.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p]
        self.libcuda.cuModuleLoadData.restype = ctypes.c_int
        self.libcuda.cuModuleGetFunction.argtypes = [
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.c_void_p,
            ctypes.c_char_p,
        ]
        self.libcuda.cuModuleGetFunction.restype = ctypes.c_int
        self.libcuda.cuMemHostGetDevicePointer_v2.argtypes = [
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.c_void_p,
            ctypes.c_uint,
        ]
        self.libcuda.cuMemHostGetDevicePointer_v2.restype = ctypes.c_int
        self.libcuda.cuLaunchKernel.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        self.libcuda.cuLaunchKernel.restype = ctypes.c_int

    def _func_for_device(self, dev_idx: int) -> ctypes.c_void_p:
        with self._lock:
            cached = self._funcs.get(dev_idx)
            if cached is not None:
                return cached[1]
            with torch.cuda.device(dev_idx):
                torch.cuda.init()
                # Ensure primary context is active on this thread.
                _ = torch.empty(1, device=f"cuda:{dev_idx}")
                mod = ctypes.c_void_p()
                rc = int(self.libcuda.cuModuleLoadData(ctypes.byref(mod), ctypes.c_char_p(self.ptx_bytes)))
                if rc != 0:
                    raise RuntimeError(f"cuModuleLoadData failed on cuda:{dev_idx} (CUresult={rc})")
                fn = ctypes.c_void_p()
                rc2 = int(
                    self.libcuda.cuModuleGetFunction(
                        ctypes.byref(fn),
                        mod,
                        b"libra_2sm_ring_allreduce_kernel",
                    )
                )
                if rc2 != 0:
                    raise RuntimeError(f"cuModuleGetFunction failed on cuda:{dev_idx} (CUresult={rc2})")
                self._funcs[dev_idx] = (mod, fn)
                return fn

    def _resolve_dev_ptr(self, ptr: int) -> int:
        dev_ptr = ctypes.c_uint64(0)
        rc = int(self.libcuda.cuMemHostGetDevicePointer_v2(ctypes.byref(dev_ptr), ctypes.c_void_p(ptr), 0))
        if rc == 0 and dev_ptr.value != 0:
            return int(dev_ptr.value)
        return int(ptr)

    def launch(
        self,
        *,
        dev_idx: int,
        data_ptr: int,
        tx_ptr: int,
        rx_ptr: int,
        ctrl_ptr: int,
        barrier_tensor: torch.Tensor,
        shard_elems: int,
        dtype_code: int,
        final_scale: float,
        timeout_ns: int,
        stream: "torch.cuda.Stream",
    ) -> None:
        fn = self._func_for_device(dev_idx)
        with torch.cuda.device(dev_idx), torch.cuda.stream(stream):
            barrier_tensor.zero_()
            a_data = ctypes.c_uint64(int(data_ptr))
            a_tx = ctypes.c_uint64(self._resolve_dev_ptr(tx_ptr))
            a_rx = ctypes.c_uint64(self._resolve_dev_ptr(rx_ptr))
            a_ctrl = ctypes.c_uint64(self._resolve_dev_ptr(ctrl_ptr))
            a_bar = ctypes.c_uint64(int(barrier_tensor.data_ptr()))
            a_elems = ctypes.c_size_t(int(shard_elems))
            a_dtype = ctypes.c_int32(int(dtype_code))
            a_scale = ctypes.c_float(float(final_scale))
            a_timeout = ctypes.c_uint64(int(timeout_ns))

            kernel_args = (ctypes.c_void_p * 9)(
                ctypes.cast(ctypes.byref(a_data), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(a_tx), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(a_rx), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(a_ctrl), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(a_bar), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(a_elems), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(a_dtype), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(a_scale), ctypes.c_void_p),
                ctypes.cast(ctypes.byref(a_timeout), ctypes.c_void_p),
            )
            rc = int(
                self.libcuda.cuLaunchKernel(
                    fn,
                    LIBRA_RING_NUM_SMS,
                    1,
                    1,
                    LIBRA_RING_THREADS_PER_SM,
                    1,
                    1,
                    0,
                    ctypes.c_void_p(stream.cuda_stream),
                    kernel_args,
                    None,
                )
            )
            if rc != 0:
                raise RuntimeError(f"cuLaunchKernel(2-SM) failed on cuda:{dev_idx} (CUresult={rc})")


class RingKernelCompiler:
    """On-demand compiler and cache for Libra's native CUDA and C++ ring kernels."""

    _lock = threading.Lock()
    _host_lib: ctypes.CDLL | None = None
    _host_attempted: bool = False
    _cuda_launcher: _CudaDriver2SMLauncher | None = None
    _cuda_attempted: bool = False

    @staticmethod
    def csrc_dir() -> Path:
        return Path(__file__).with_name("csrc")

    @staticmethod
    def _cache_dir() -> Path:
        base = Path(os.environ.get("LIBRA_CSRC_CACHE_DIR", tempfile.gettempdir())) / "libra_csrc_cache"
        base.mkdir(parents=True, exist_ok=True)
        return base

    @staticmethod
    def _ext_suffix() -> str:
        return ".dylib" if platform.system() == "Darwin" else ".so"

    @classmethod
    def load_host_lib(cls) -> ctypes.CDLL | None:
        with cls._lock:
            if cls._host_lib is not None:
                return cls._host_lib
            if cls._host_attempted:
                return None
            cls._host_attempted = True

            compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
            if compiler is None:
                return None

            src = cls.csrc_dir() / "decoupled_ring_host.cpp"
            hdr = cls.csrc_dir() / "decoupled_ring_common.h"
            if not src.exists() or not hdr.exists():
                return None

            digest = hashlib.sha256(src.read_bytes() + hdr.read_bytes()).hexdigest()[:16]
            out_path = cls._cache_dir() / f"libdecoupled_ring_host_{digest}{cls._ext_suffix()}"
            if not out_path.exists():
                tmp_out = out_path.with_suffix(f".tmp.{os.getpid()}{cls._ext_suffix()}")
                cmd = [
                    compiler,
                    "-O3",
                    "-std=c++17",
                    "-shared",
                    "-fPIC",
                    "-pthread",
                    "-I",
                    str(cls.csrc_dir()),
                    str(src),
                    "-o",
                    str(tmp_out),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    tmp_out.unlink(missing_ok=True)
                    return None
                tmp_out.replace(out_path)

            lib = ctypes.CDLL(str(out_path))
            lib.libra_launch_2sm_ring_allreduce_host_async.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_size_t,
                ctypes.c_int,
                ctypes.c_float,
                ctypes.c_uint64,
            ]
            lib.libra_launch_2sm_ring_allreduce_host_async.restype = ctypes.c_void_p
            lib.libra_wait_ring_allreduce_host.argtypes = [ctypes.c_void_p]
            lib.libra_wait_ring_allreduce_host.restype = ctypes.c_int
            cls._host_lib = lib
            return lib

    @staticmethod
    def _max_ptx_isa_for_driver(driver_version: int) -> str | None:
        if driver_version >= 13000:
            return None  # Keep nvcc's native PTX header on CUDA 13+ drivers.
        if driver_version >= 12060:
            return "8.5"
        if driver_version >= 12040:
            return "8.4"
        if driver_version >= 12020:
            return "8.2"
        if driver_version >= 12000:
            return "8.0"
        return "7.8"

    @classmethod
    def load_cuda_launcher(cls) -> _CudaDriver2SMLauncher | None:
        with cls._lock:
            if cls._cuda_launcher is not None:
                return cls._cuda_launcher
            if cls._cuda_attempted:
                return None
            cls._cuda_attempted = True

            if not torch.cuda.is_available():
                return None
            nvcc = shutil.which("nvcc")
            if nvcc is None:
                cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH") or "/usr/local/cuda"
                candidate = Path(cuda_home) / "bin" / "nvcc"
                if candidate.exists():
                    nvcc = str(candidate)
            if nvcc is None:
                return None

            try:
                libcuda = ctypes.CDLL("libcuda.so.1")
            except OSError:
                return None

            libcuda.cuDriverGetVersion.argtypes = [ctypes.POINTER(ctypes.c_int)]
            libcuda.cuDriverGetVersion.restype = ctypes.c_int
            drv_ver = ctypes.c_int(0)
            if int(libcuda.cuDriverGetVersion(ctypes.byref(drv_ver))) != 0:
                return None

            src = cls.csrc_dir() / "decoupled_ring_kernel.cu"
            hdr = cls.csrc_dir() / "decoupled_ring_common.h"
            if not src.exists() or not hdr.exists():
                return None

            major, minor = torch.cuda.get_device_capability()
            compute_arch = f"compute_{major}{minor}"
            max_ptx = cls._max_ptx_isa_for_driver(int(drv_ver.value))
            digest = hashlib.sha256(
                src.read_bytes() + hdr.read_bytes() + f"{compute_arch}:{max_ptx}".encode()
            ).hexdigest()[:16]
            ptx_path = cls._cache_dir() / f"decoupled_ring_{compute_arch}_{digest}.ptx"
            if not ptx_path.exists():
                tmp_ptx = ptx_path.with_suffix(f".tmp.{os.getpid()}.ptx")
                cmd = [
                    nvcc,
                    "-O3",
                    "-std=c++17",
                    "-ptx",
                    f"-arch={compute_arch}",
                    "-I",
                    str(cls.csrc_dir()),
                    str(src),
                    "-o",
                    str(tmp_ptx),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    tmp_ptx.unlink(missing_ok=True)
                    return None
                ptx_text = tmp_ptx.read_text(encoding="utf-8")
                if max_ptx is not None:
                    ptx_text = re.sub(
                        r"^\.version\s+[0-9]+\.[0-9]+",
                        f".version {max_ptx}",
                        ptx_text,
                        count=1,
                        flags=re.MULTILINE,
                    )
                    tmp_ptx.write_text(ptx_text, encoding="utf-8")
                tmp_ptx.replace(ptx_path)

            cls._cuda_launcher = _CudaDriver2SMLauncher(libcuda, ptx_path.read_bytes())
            return cls._cuda_launcher


class TwoSMRingKernelExecutor:
    """Dispatches the 2-SM Ring ReduceScatter + AllGather kernel asynchronously."""

    def __init__(self):
        self._cuda_streams: dict[int, "torch.cuda.Stream"] = {}
        self._cuda_barriers: dict[int, torch.Tensor] = {}
        self._lock = threading.Lock()

    @property
    def backend_name(self) -> str:
        if torch.cuda.is_available() and RingKernelCompiler.load_cuda_launcher() is not None:
            return "cuda_2sm_native"
        if RingKernelCompiler.load_host_lib() is not None:
            return "cpp_2sm_native"
        return "python_fallback"

    def launch_async(
        self,
        *,
        data_buf: torch.Tensor,
        tx_staging_buf: torch.Tensor,
        rx_staging_buf: torch.Tensor,
        descriptor: HostPinnedRingDescriptor,
        shard_elems: int,
        final_scale: float = 1.0,
        timeout_s: float = 10.0,
    ) -> AsyncRingKernelLaunch:
        if not data_buf.is_contiguous() or not tx_staging_buf.is_contiguous() or not rx_staging_buf.is_contiguous():
            raise ValueError("ring kernel buffers must be contiguous")
        dtype_code = _dtype_code(data_buf.dtype)
        timeout_ns = max(0, int(timeout_s * 1e9)) if timeout_s > 0 else 0
        descriptor.reset_for_launch()

        if data_buf.is_cuda:
            cuda_launcher = RingKernelCompiler.load_cuda_launcher()
            if cuda_launcher is None:
                raise RuntimeError("CUDA tensor provided to TwoSMRingKernelExecutor, but nvcc/CUDA ring launcher is unavailable")
            dev_idx = data_buf.device.index or 0
            with self._lock:
                stream = self._cuda_streams.get(dev_idx)
                if stream is None:
                    with torch.cuda.device(dev_idx):
                        stream = torch.cuda.Stream(device=dev_idx)
                        barrier = torch.zeros(16, dtype=torch.uint8, device=data_buf.device)
                    self._cuda_streams[dev_idx] = stream
                    self._cuda_barriers[dev_idx] = barrier
                else:
                    barrier = self._cuda_barriers[dev_idx]

            # Ensure prior compute work producing `data_buf` on the current stream
            # is visible to the dedicated 2-SM communication stream.
            current_stream = torch.cuda.current_stream(device=dev_idx)
            stream.wait_stream(current_stream)
            cuda_launcher.launch(
                dev_idx=dev_idx,
                data_ptr=data_buf.data_ptr(),
                tx_ptr=tx_staging_buf.data_ptr(),
                rx_ptr=rx_staging_buf.data_ptr(),
                ctrl_ptr=descriptor.data_ptr,
                barrier_tensor=barrier,
                shard_elems=shard_elems,
                dtype_code=dtype_code,
                final_scale=final_scale,
                timeout_ns=timeout_ns,
                stream=stream,
            )
            return _CudaStreamHandle(
                stream=stream,
                descriptor=descriptor,
                keepalive=(data_buf, tx_staging_buf, rx_staging_buf, barrier),
            )

        host_lib = RingKernelCompiler.load_host_lib()
        if host_lib is not None:
            raw = host_lib.libra_launch_2sm_ring_allreduce_host_async(
                ctypes.c_void_p(data_buf.data_ptr()),
                ctypes.c_void_p(tx_staging_buf.data_ptr()),
                ctypes.c_void_p(rx_staging_buf.data_ptr()),
                descriptor.c_ptr,
                ctypes.c_size_t(shard_elems),
                ctypes.c_int(dtype_code),
                ctypes.c_float(final_scale),
                ctypes.c_uint64(timeout_ns),
            )
            return _HostLibHandle(lib=host_lib, raw_handle=ctypes.c_void_p(raw))

        return self._launch_python_fallback(
            data_buf=data_buf,
            tx_staging_buf=tx_staging_buf,
            rx_staging_buf=rx_staging_buf,
            descriptor=descriptor,
            shard_elems=shard_elems,
            final_scale=final_scale,
            timeout_s=timeout_s,
        )

    @staticmethod
    def _launch_python_fallback(
        *,
        data_buf: torch.Tensor,
        tx_staging_buf: torch.Tensor,
        rx_staging_buf: torch.Tensor,
        descriptor: HostPinnedRingDescriptor,
        shard_elems: int,
        final_scale: float,
        timeout_s: float,
    ) -> _PythonFallbackHandle:
        def _worker():
            topo = descriptor.topology()
            n = topo.ring_size
            r = topo.ring_index
            flat = data_buf.view(-1)
            if n == 1:
                if final_scale != 1.0:
                    flat[:shard_elems].mul_(final_scale)
                descriptor.c_ptr[CTRL_STATUS] = RING_STATUS_OK
                return
            rs_steps = n - 1
            for step in range(2 * rs_steps):
                seq = step + 1
                is_rs = step < rs_steps
                k = step if is_rs else (step - rs_steps)
                send_s = (r - k) % n if is_rs else (r + 1 - k) % n
                recv_s = (r - k - 1) % n if is_rs else (r - k) % n
                tx_staging_buf.view(-1)[:shard_elems].copy_(
                    flat[send_s * shard_elems : (send_s + 1) * shard_elems]
                )
                descriptor.c_ptr[CTRL_TX_READY_SEQ] = seq
                deadline = time.monotonic() + timeout_s if timeout_s > 0 else None
                while True:
                    if descriptor.aborted:
                        descriptor.c_ptr[CTRL_STATUS] = RING_STATUS_ABORTED
                        return
                    if descriptor.rx_ready_seq >= seq:
                        break
                    if deadline is not None and time.monotonic() > deadline:
                        descriptor.c_ptr[CTRL_STATUS] = RING_STATUS_TIMEOUT
                        return
                    time.sleep(0.0002)
                dst = flat[recv_s * shard_elems : (recv_s + 1) * shard_elems]
                src = rx_staging_buf.view(-1)[:shard_elems]
                if is_rs:
                    dst.add_(src)
                    if k == rs_steps - 1 and final_scale != 1.0:
                        dst.mul_(final_scale)
                else:
                    dst.copy_(src)
                descriptor.c_ptr[CTRL_COMPLETED_STEP] = seq
            descriptor.c_ptr[CTRL_STATUS] = RING_STATUS_OK

        th = threading.Thread(target=_worker, name="libra-ring-py-fallback", daemon=True)
        th.start()
        return _PythonFallbackHandle(thread=th, descriptor=descriptor)
