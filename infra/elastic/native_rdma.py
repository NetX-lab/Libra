"""In-memory persistent libibverbs RDMA gradient transport with bidirectional updates.

Upgrades the legacy temporary-file + per-transfer `fork/exec` wrapper to a
persistent in-memory RC QP session (`csrc/libra_ibverbs.c` via `LibIbverbsRuntime`):
* Zero temporary `.pt` disk I/O and zero subprocess spawning per step;
* Persistent Reliable-Connected (RC) Queue Pairs with pre-registered host-pinned
  Memory Regions (`ibv_reg_mr`);
* Raw contiguous tensor memory framing (no `torch.save` tensor pickling);
* Full bidirectional return path (`publish_update` / `expect_update=True`) for
  Appendix D.2 lock-step Hybrid optimizer updates;
* Optional zero-disk `TCP_NODELAY` memory fallback for development / CPU CI
  machines without InfiniBand / RoCE hardware.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from RL_Framework.infra.elastic.decoupled_ring_transport import LibIbverbsRuntime
from RL_Framework.infra.elastic.gradient_ipc import GradientEndpoint, GradientUpdate
from RL_Framework.infra.elastic.hybrid_pool import DEFAULT_CHUNK_BYTES, GradientPayload


_FRAME_LEN = struct.Struct("!Q")
_ACK_OK = b"\x01"
_ACK_ERR = b"\x00"

_STR_TO_DTYPE: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
_DTYPE_TO_STR: dict[torch.dtype, str] = {v: k for k, v in _STR_TO_DTYPE.items()}


class NativeRDMAError(RuntimeError):
    pass


@dataclass(frozen=True)
class NativeRDMAConfig:
    device: str = "mlx5_0"
    gid_index: int = 0
    ib_port: int = 1
    max_bytes: int = 64 * 1024 * 1024
    chunk_bytes: int = DEFAULT_CHUNK_BYTES
    require_hardware_verbs: bool = False
    helper_path: str = ""


def _pack_tensors_in_memory(
    header_meta: dict[str, object],
    tensors: tuple[torch.Tensor, ...],
) -> bytes:
    specs: list[dict[str, object]] = []
    raw_views: list[bytes | memoryview] = []
    for t in tensors:
        cpu_t = t.detach().cpu().contiguous()
        dtype_name = _DTYPE_TO_STR.get(cpu_t.dtype)
        if dtype_name is None:
            raise TypeError(f"unsupported tensor dtype for RDMA framing: {cpu_t.dtype}")
        nbytes = cpu_t.numel() * cpu_t.element_size()
        specs.append(
            {
                "dtype": dtype_name,
                "shape": list(cpu_t.shape),
                "nbytes": nbytes,
            }
        )
        raw_views.append(memoryview(cpu_t.view(torch.uint8).numpy()) if nbytes > 0 else b"")

    full_meta = {**header_meta, "tensors": specs}
    meta_bytes = json.dumps(full_meta, separators=(",", ":")).encode("utf-8")
    return b"".join([struct.pack("!I", len(meta_bytes)), meta_bytes, *raw_views])


def _unpack_tensors_from_memory(frame: bytes) -> tuple[dict[str, object], tuple[torch.Tensor, ...]]:
    if len(frame) < 4:
        raise ValueError("corrupted RDMA memory frame: missing metadata length")
    (meta_len,) = struct.unpack("!I", frame[:4])
    meta_end = 4 + meta_len
    if len(frame) < meta_end:
        raise ValueError("corrupted RDMA memory frame: truncated metadata")
    meta = json.loads(frame[4:meta_end].decode("utf-8"))
    offset = meta_end
    tensors: list[torch.Tensor] = []
    for spec in meta.get("tensors", []):
        dtype = _STR_TO_DTYPE[str(spec["dtype"])]
        shape = tuple(int(d) for d in spec["shape"])
        nbytes = int(spec["nbytes"])
        if offset + nbytes > len(frame):
            raise ValueError("corrupted RDMA memory frame: truncated tensor body")
        out = torch.empty(shape, dtype=dtype, device="cpu")
        if nbytes > 0:
            ctypes.memmove(out.data_ptr(), frame[offset : offset + nbytes], nbytes)
        tensors.append(out)
        offset += nbytes
    return meta, tuple(tensors)


class _BidirectionalMemoryChannel:
    """Persistent bidirectional frame channel over libibverbs RC QP or TCP_NODELAY."""

    def __init__(
        self,
        sock: socket.socket,
        *,
        ibv_lib: ctypes.CDLL | None,
        config: NativeRDMAConfig,
        timeout_s: float,
    ):
        self.sock = sock
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.ibv_lib = ibv_lib
        self.ibv_sess: int | None = None
        if self.ibv_lib is not None:
            ptr = self.ibv_lib.libra_ibv_session_from_fd(
                sock.fileno(),
                config.device.encode("utf-8"),
                int(config.ib_port),
                int(config.gid_index),
                max(4096, int(config.chunk_bytes)),
                max(1000, int(timeout_s * 1000)),
            )
            if not ptr:
                raise NativeRDMAError("failed to initialize persistent libibverbs RC QP session")
            self.ibv_sess = int(ptr)

    @property
    def mode(self) -> str:
        return "ibverbs_rc_qp" if self.ibv_sess is not None else "tcp_memory"

    def send_frame(self, data: bytes, *, timeout_s: float) -> None:
        if self.ibv_sess is not None and self.ibv_lib is not None:
            buf = ctypes.create_string_buffer(data, len(data))
            rc = int(
                self.ibv_lib.libra_ibv_send_bytes(
                    ctypes.c_void_p(self.ibv_sess),
                    ctypes.cast(buf, ctypes.c_void_p),
                    ctypes.c_size_t(len(data)),
                    ctypes.c_int(max(500, int(timeout_s * 1000))),
                )
            )
            if rc != 0:
                raise NativeRDMAError(f"libibverbs send failed (rc={rc})")
        else:
            self.sock.settimeout(timeout_s)
            self.sock.sendall(_FRAME_LEN.pack(len(data)))
            self.sock.sendall(data)

    def recv_frame(self, *, timeout_s: float) -> bytes:
        if self.ibv_sess is not None and self.ibv_lib is not None:
            next_len = ctypes.c_uint64(0)
            timeout_ms = max(100, int(timeout_s * 1000))
            if (
                self.ibv_lib.libra_ibv_peek_next_len(
                    ctypes.c_void_p(self.ibv_sess),
                    ctypes.byref(next_len),
                    timeout_ms,
                )
                != 0
            ):
                raise TimeoutError("timed out waiting for libibverbs frame header")
            nbytes = int(next_len.value)
            out_buf = ctypes.create_string_buffer(nbytes)
            rc = int(
                self.ibv_lib.libra_ibv_recv_body(
                    ctypes.c_void_p(self.ibv_sess),
                    ctypes.cast(out_buf, ctypes.c_void_p),
                    ctypes.c_size_t(nbytes),
                    timeout_ms,
                )
            )
            if rc != 0:
                raise NativeRDMAError(f"libibverbs recv failed (rc={rc})")
            return out_buf.raw
        else:
            self.sock.settimeout(timeout_s)
            hdr = self._recv_tcp_exact(_FRAME_LEN.size)
            (nbytes,) = _FRAME_LEN.unpack(hdr)
            return self._recv_tcp_exact(nbytes)

    def _recv_tcp_exact(self, nbytes: int) -> bytes:
        buf = bytearray(nbytes)
        view = memoryview(buf)
        got = 0
        while got < nbytes:
            n = self.sock.recv_into(view[got:])
            if n == 0:
                raise ConnectionError("RDMA memory channel closed")
            got += n
        return bytes(buf)

    def close(self) -> None:
        if self.ibv_sess is not None and self.ibv_lib is not None:
            self.ibv_lib.libra_ibv_session_close(ctypes.c_void_p(self.ibv_sess))
            self.ibv_sess = None
        try:
            self.sock.close()
        except OSError:
            pass


class NativeRDMAFileTransfer:
    """Legacy one-way file helper retained for backwards compatibility."""

    def __init__(self, config: NativeRDMAConfig | None = None):
        self.config = config or NativeRDMAConfig()

    @staticmethod
    def source_path() -> Path:
        return Path(__file__).with_name("native_rdma_verbs_xfer.c")

    def helper_path(self) -> Path:
        if self.config.helper_path:
            return Path(self.config.helper_path)
        return Path(tempfile.gettempdir()) / "rl_framework_native_rdma_verbs_xfer"

    @staticmethod
    def is_system_available() -> bool:
        return LibIbverbsRuntime.is_hardware_available() and bool(shutil.which("ibv_devinfo"))

    def build_helper(self, *, force: bool = False) -> Path:
        helper = self.helper_path()
        src = self.source_path()
        if not src.exists():
            raise NativeRDMAError(f"native RDMA source missing: {src}")
        if helper.exists() and not force and helper.stat().st_mtime >= src.stat().st_mtime:
            return helper
        cmd = ["gcc", "-O2", "-Wall", "-Wextra", str(src), "-libverbs", "-o", str(helper)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise NativeRDMAError(
                "failed to build native RDMA helper\n"
                f"cmd={' '.join(cmd)}\nstdout={proc.stdout}\nstderr={proc.stderr}"
            )
        return helper

    @staticmethod
    def _free_tcp_port(host: str) -> int:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind((host, 0))
            return int(sock.getsockname()[1])


class NativeRDMAGradientClient:
    """Persistent in-memory RDMA client with bidirectional `GradientUpdate` support."""

    def __init__(
        self,
        endpoint: GradientEndpoint,
        *,
        rdma_config: NativeRDMAConfig | None = None,
        timeout_s: float = 300.0,
    ):
        self.endpoint = endpoint
        self.config = rdma_config or NativeRDMAConfig()
        self.timeout_s = float(timeout_s)
        self._ibv_lib = LibIbverbsRuntime.load()
        if self.config.require_hardware_verbs and self._ibv_lib is None:
            raise NativeRDMAError("hardware libibverbs requested, but no RDMA device/library is available")
        self._channel: _BidirectionalMemoryChannel | None = None
        self._lock = threading.Lock()

    @property
    def transport_mode(self) -> str:
        return "ibverbs_rc_qp" if self._ibv_lib is not None else "tcp_memory"

    def _ensure_channel(self) -> _BidirectionalMemoryChannel:
        if self._channel is not None:
            return self._channel
        sock = socket.create_connection(
            (self.endpoint.host, int(self.endpoint.port)),
            timeout=self.timeout_s,
        )
        self._channel = _BidirectionalMemoryChannel(
            sock,
            ibv_lib=self._ibv_lib,
            config=self.config,
            timeout_s=self.timeout_s,
        )
        return self._channel

    def close(self) -> None:
        with self._lock:
            if self._channel is not None:
                self._channel.close()
                self._channel = None

    def send(
        self,
        payload: GradientPayload,
        *,
        expect_update: bool = False,
    ) -> GradientUpdate | None:
        frame = _pack_tensors_in_memory(
            {
                "protocol_version": 5,
                "authkey": self.endpoint.authkey,
                "replica_id": payload.replica_id,
                "target_core_id": payload.target_core_id,
                "zero_placeholder": bool(payload.zero_placeholder),
                "replica_rank": int(payload.replica_rank),
                "replica_world_size": int(payload.replica_world_size),
                "step": int(payload.step),
                "state_version": int(payload.state_version),
                "membership_epoch": int(payload.membership_epoch),
                "sample_count": int(payload.sample_count),
                "global_sample_count": int(payload.global_sample_count),
                "stats": dict(payload.stats),
                "expect_update": bool(expect_update),
            },
            payload.tensors,
        )
        if len(frame) > self.config.max_bytes:
            raise NativeRDMAError(
                f"gradient payload frame ({len(frame)}B) exceeds max_bytes ({self.config.max_bytes}B)"
            )

        with self._lock:
            for attempt in range(2):
                try:
                    ch = self._ensure_channel()
                    ch.send_frame(frame, timeout_s=self.timeout_s)
                    ack = ch.recv_frame(timeout_s=self.timeout_s)
                    if ack != _ACK_OK:
                        raise PermissionError("native RDMA server rejected gradient payload")
                    if not expect_update:
                        return None
                    upd_frame = ch.recv_frame(timeout_s=self.timeout_s)
                    upd_meta, upd_tensors = _unpack_tensors_from_memory(upd_frame)
                    return GradientUpdate(
                        replica_id=str(upd_meta["replica_id"]),
                        tensors=upd_tensors,
                        step=int(upd_meta["step"]),
                        state_version=int(upd_meta["state_version"]),
                        membership_epoch=int(upd_meta["membership_epoch"]),
                    )
                except (ConnectionError, OSError):
                    if self._channel is not None:
                        self._channel.close()
                        self._channel = None
                    if attempt == 1:
                        raise
        return None


class NativeRDMAGradientServer:
    """Persistent in-memory RDMA gradient receiver with `publish_update()`."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        authkey: str = "",
        on_payload: Callable[[GradientPayload], None] | None = None,
        rdma_config: NativeRDMAConfig | None = None,
        work_dir: str | os.PathLike | None = None,
        update_timeout: float = 300.0,
    ):
        del work_dir  # Kept for signature compatibility; zero disk files are written.
        self.host = host
        self.port = int(port)
        self.authkey = authkey
        self.on_payload = on_payload or (lambda payload: None)
        self.config = rdma_config or NativeRDMAConfig()
        self.update_timeout = float(update_timeout)

        self._ibv_lib = LibIbverbsRuntime.load()
        if self.config.require_hardware_verbs and self._ibv_lib is None:
            raise NativeRDMAError("hardware libibverbs requested, but no RDMA device/library is available")

        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._handlers: set[threading.Thread] = set()
        self._handler_lock = threading.Lock()
        self._stop = threading.Event()
        self._received = 0
        self._last_error: Exception | None = None

        self._update_cond = threading.Condition()
        self._updates: dict[tuple[str, int, int], GradientUpdate] = {}

    @property
    def transport_mode(self) -> str:
        return "ibverbs_rc_qp" if self._ibv_lib is not None else "tcp_memory"

    @property
    def endpoint(self) -> GradientEndpoint:
        if self._sock is None:
            raise RuntimeError("NativeRDMAGradientServer is not started")
        bind_host, bind_port = self._sock.getsockname()
        pub_host = self.host if self.host not in {"0.0.0.0", ""} else bind_host
        return GradientEndpoint(str(pub_host), int(bind_port), self.authkey)

    @property
    def received_count(self) -> int:
        return self._received

    @property
    def last_error(self) -> Exception | None:
        return self._last_error

    def start(self) -> GradientEndpoint:
        if self._sock is not None:
            return self.endpoint
        self._stop.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(64)
        sock.settimeout(0.25)
        self._sock = sock
        self._thread = threading.Thread(
            target=self._accept_loop,
            name="native-rdma-gradient-server",
            daemon=True,
        )
        self._thread.start()
        return self.endpoint

    def close(self) -> None:
        self._stop.set()
        with self._update_cond:
            self._update_cond.notify_all()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        with self._handler_lock:
            handlers = list(self._handlers)
        for h in handlers:
            h.join(timeout=2.0)
        self._sock = None
        self._thread = None

    def publish_update(self, update: GradientUpdate) -> None:
        key = (update.replica_id, int(update.step), int(update.membership_epoch))
        with self._update_cond:
            self._updates[key] = update
            self._update_cond.notify_all()

    def _wait_for_update(self, payload: GradientPayload) -> GradientUpdate:
        key = (payload.replica_id, int(payload.step), int(payload.membership_epoch))
        deadline = time.monotonic() + self.update_timeout if self.update_timeout > 0 else None
        with self._update_cond:
            while key not in self._updates and not self._stop.is_set():
                rem = (deadline - time.monotonic()) if deadline is not None else None
                if rem is not None and rem <= 0:
                    raise TimeoutError(f"timed out waiting for post-AllReduce RDMA update: {key}")
                self._update_cond.wait(timeout=min(rem, 0.25) if rem is not None else 0.25)
            if key not in self._updates:
                raise RuntimeError("NativeRDMAGradientServer closed before update was published")
            return self._updates.pop(key)

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            th = threading.Thread(
                target=self._serve_session,
                args=(conn,),
                name="native-rdma-session",
                daemon=True,
            )
            with self._handler_lock:
                self._handlers.add(th)
            th.start()

    def _serve_session(self, conn: socket.socket) -> None:
        ch: _BidirectionalMemoryChannel | None = None
        try:
            ch = _BidirectionalMemoryChannel(
                conn,
                ibv_lib=self._ibv_lib,
                config=self.config,
                timeout_s=self.update_timeout,
            )
            while not self._stop.is_set():
                try:
                    raw = ch.recv_frame(timeout_s=1.0)
                except TimeoutError:
                    continue
                except (ConnectionError, OSError):
                    break

                try:
                    meta, tensors = _unpack_tensors_from_memory(raw)
                    if self.authkey and meta.get("authkey", "") != self.authkey:
                        ch.send_frame(_ACK_ERR, timeout_s=5.0)
                        raise PermissionError("invalid native RDMA gradient authkey")

                    payload = GradientPayload(
                        replica_id=str(meta["replica_id"]),
                        target_core_id=str(meta["target_core_id"]),
                        tensors=tensors,
                        zero_placeholder=bool(meta.get("zero_placeholder", False)),
                        replica_rank=int(meta.get("replica_rank", 0)),
                        replica_world_size=int(meta.get("replica_world_size", 1)),
                        step=int(meta.get("step", -1)),
                        state_version=int(meta.get("state_version", -1)),
                        membership_epoch=int(meta.get("membership_epoch", 0)),
                        sample_count=int(meta.get("sample_count", 1)),
                        global_sample_count=int(meta.get("global_sample_count", 0)),
                        stats=dict(meta.get("stats", {})),
                    )
                    expect_update = bool(meta.get("expect_update", False))
                    self.on_payload(payload)
                    self._received += 1
                    ch.send_frame(_ACK_OK, timeout_s=5.0)

                    if expect_update:
                        upd = self._wait_for_update(payload)
                        upd_frame = _pack_tensors_in_memory(
                            {
                                "replica_id": upd.replica_id,
                                "step": int(upd.step),
                                "state_version": int(upd.state_version),
                                "membership_epoch": int(upd.membership_epoch),
                            },
                            upd.tensors,
                        )
                        ch.send_frame(upd_frame, timeout_s=self.update_timeout)
                except Exception as exc:
                    self._last_error = exc
                    break
        except Exception as exc:
            self._last_error = exc
        finally:
            if ch is not None:
                ch.close()
            else:
                try:
                    conn.close()
                except OSError:
                    pass
            with self._handler_lock:
                self._handlers.discard(threading.current_thread())
