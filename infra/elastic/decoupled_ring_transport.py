"""Decoupled Ring AllReduce data-plane transport with 16 MB chunk pipelining.

Combines:
1. `ReplicaControlAgent` / `RingConsensusService` (CPU async control plane);
2. `HostPinnedRingDescriptor` + `TwoSMRingKernelExecutor` (2-SM GPU/C++ ring
   ReduceScatter + AllGather kernel with host-pinned flag busy-polling and
   software timeouts);
3. Persistent peer-to-peer data channels (libibverbs RC QP memory regions when
   available, or zero-disk persistent TCP memory framing) with fixed-size 16 MB
   chunk pipelining and inflight window congestion control (§6, Appendix C).
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import socket
import struct
import subprocess
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import torch

from RL_Framework.infra.elastic.consensus_control_plane import (
    ReplicaControlAgent,
    RingMemberEndpoint,
    RingRoutingSnapshot,
)
from RL_Framework.infra.elastic.hybrid_pool import DEFAULT_CHUNK_BYTES
from RL_Framework.infra.elastic.ring_kernel_ops import (
    HostPinnedRingDescriptor,
    RING_STATUS_ABORTED,
    RING_STATUS_OK,
    RING_STATUS_TIMEOUT,
    RingKernelAbortedError,
    RingKernelTimeoutError,
    TwoSMRingKernelExecutor,
)


# Wire header: magic(4B) | epoch(i32) | exchange_seq(i32) | chunk_idx(i32) | step_seq(i32) | nbytes(u32)
_RING_WIRE_MAGIC = 0x4C425247  # 'LBRG'
_RING_WIRE_HDR = struct.Struct("!IiiiiI")


class LibIbverbsRuntime:
    """Loader for `csrc/libra_ibverbs.c` persistent RC QP in-memory transport."""

    _lock = threading.Lock()
    _lib: ctypes.CDLL | None = None
    _attempted: bool = False

    @staticmethod
    def is_hardware_available() -> bool:
        if not Path("/usr/include/infiniband/verbs.h").exists():
            return False
        compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
        if compiler is None:
            return False
        dev_ib = Path("/dev/infiniband")
        if not dev_ib.is_dir() or not any(
            os.access(u, os.R_OK | os.W_OK) for u in dev_ib.glob("uverbs*")
        ):
            return False
        ib_dir = Path("/sys/class/infiniband")
        if not ib_dir.exists():
            return False
        for dev_dir in ib_dir.iterdir():
            for state_file in (dev_dir / "ports").glob("*/state"):
                try:
                    if "ACTIVE" in state_file.read_text(encoding="utf-8"):
                        return True
                except OSError:
                    continue
        return False

    @classmethod
    def load(cls) -> ctypes.CDLL | None:
        with cls._lock:
            if cls._lib is not None:
                return cls._lib
            if cls._attempted:
                return None
            cls._attempted = True

            if not cls.is_hardware_available():
                return None
            compiler = shutil.which("gcc") or shutil.which("clang") or shutil.which("cc")
            if compiler is None:
                return None

            src = Path(__file__).with_name("csrc") / "libra_ibverbs.c"
            if not src.exists():
                return None

            suffix = ".dylib" if platform.system() == "Darwin" else ".so"
            cache_dir = Path(os.environ.get("LIBRA_CSRC_CACHE_DIR", tempfile.gettempdir())) / "libra_csrc_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256(src.read_bytes()).hexdigest()[:16]
            out_path = cache_dir / f"libra_ibverbs_{digest}{suffix}"
            if not out_path.exists():
                tmp_out = out_path.with_suffix(f".tmp.{os.getpid()}{suffix}")
                cmd = [compiler, "-O3", "-shared", "-fPIC", str(src), "-libverbs", "-o", str(tmp_out)]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    tmp_out.unlink(missing_ok=True)
                    return None
                tmp_out.replace(out_path)

            lib = ctypes.CDLL(str(out_path))
            lib.libra_ibv_session_from_fd.argtypes = [
                ctypes.c_int,
                ctypes.c_char_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.libra_ibv_session_from_fd.restype = ctypes.c_void_p
            lib.libra_ibv_send_bytes.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.libra_ibv_send_bytes.restype = ctypes.c_int
            lib.libra_ibv_send_header_and_body.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.libra_ibv_send_header_and_body.restype = ctypes.c_int
            lib.libra_ibv_peek_next_len.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.c_int,
            ]
            lib.libra_ibv_peek_next_len.restype = ctypes.c_int
            lib.libra_ibv_recv_body.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_size_t,
                ctypes.c_int,
            ]
            lib.libra_ibv_recv_body.restype = ctypes.c_int
            lib.libra_ibv_session_close.argtypes = [ctypes.c_void_p]
            lib.libra_ibv_session_close.restype = None
            cls._lib = lib
            return lib


def _recv_exact_into(sock: socket.socket, target: memoryview) -> None:
    got = 0
    total = len(target)
    while got < total:
        n = sock.recv_into(target[got:])
        if n == 0:
            raise ConnectionError("ring peer socket closed")
        got += n


@dataclass
class _PipelineSlot:
    descriptor: HostPinnedRingDescriptor
    tx_staging: torch.Tensor | None = None
    rx_staging: torch.Tensor | None = None

    def ensure_staging(self, shard_elems: int, dtype: torch.dtype, *, pin_memory: bool) -> tuple[torch.Tensor, torch.Tensor]:
        if (
            self.tx_staging is None
            or self.rx_staging is None
            or self.tx_staging.dtype != dtype
            or self.tx_staging.numel() < shard_elems
        ):
            tx = torch.empty(shard_elems, dtype=dtype, device="cpu")
            rx = torch.empty(shard_elems, dtype=dtype, device="cpu")
            if pin_memory:
                tx = tx.pin_memory()
                rx = rx.pin_memory()
            self.tx_staging = tx
            self.rx_staging = rx
        return self.tx_staging[:shard_elems], self.rx_staging[:shard_elems]


class RingPeerChannelServer:
    """Persistent in-memory ring data channel (RDMA RC QP or TCP_NODELAY framing)."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        use_ibverbs: bool | str = "auto",
        ib_device: str = "auto",
        ib_port: int = 1,
        gid_index: int = 0,
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
    ):
        self.host = host
        self.port = int(port)
        self.ib_device = ib_device
        self.ib_port = int(ib_port)
        self.gid_index = int(gid_index)
        self.chunk_bytes = int(chunk_bytes)
        want_ibv = (
            LibIbverbsRuntime.is_hardware_available()
            if (isinstance(use_ibverbs, str) and use_ibverbs.lower() == "auto")
            else bool(use_ibverbs)
        )
        self._ibv_lib = LibIbverbsRuntime.load() if want_ibv else None

        self._sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._conn_threads: set[threading.Thread] = set()
        self._stop = threading.Event()

        self._inbox_lock = threading.Lock()
        self._inbox_cond = threading.Condition(self._inbox_lock)
        # Key: (epoch, exchange_seq, chunk_idx, step_seq) -> payload bytes
        self._inbox: dict[tuple[int, int, int, int], bytes] = {}
        self._highest_seen_epoch = 0

        self._out_lock = threading.Lock()
        # Key: (host, port) -> (socket, optional ibv_session_ptr)
        self._outbound: dict[tuple[str, int], tuple[socket.socket, int | None]] = {}

    @property
    def uses_ibverbs(self) -> bool:
        return self._ibv_lib is not None

    @property
    def endpoint(self) -> tuple[str, int]:
        if self._sock is None:
            raise RuntimeError("RingPeerChannelServer is not started")
        bind_host, bind_port = self._sock.getsockname()
        pub_host = self.host if self.host not in {"0.0.0.0", ""} else bind_host
        return str(pub_host), int(bind_port)

    @property
    def highest_seen_epoch(self) -> int:
        with self._inbox_lock:
            return self._highest_seen_epoch

    def start(self) -> tuple[str, int]:
        if self._sock is not None:
            return self.endpoint
        self._stop.clear()
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.listen(64)
        sock.settimeout(0.2)
        self._sock = sock
        self._accept_thread = threading.Thread(
            target=self._accept_loop,
            name="libra-ring-data-accept",
            daemon=True,
        )
        self._accept_thread.start()
        return self.endpoint

    def close(self) -> None:
        self._stop.set()
        with self._inbox_cond:
            self._inbox_cond.notify_all()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        with self._out_lock:
            conns = list(self._outbound.values())
            self._outbound.clear()
        for sock, ibv_sess in conns:
            if ibv_sess and self._ibv_lib is not None:
                self._ibv_lib.libra_ibv_session_close(ctypes.c_void_p(ibv_sess))
            try:
                sock.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
        for th in list(self._conn_threads):
            th.join(timeout=1.0)
        self._sock = None
        self._accept_thread = None

    def invalidate_peer(self, host: str, port: int) -> None:
        with self._out_lock:
            entry = self._outbound.pop((host, int(port)), None)
        if entry is not None:
            sock, ibv_sess = entry
            if ibv_sess and self._ibv_lib is not None:
                self._ibv_lib.libra_ibv_session_close(ctypes.c_void_p(ibv_sess))
            try:
                sock.close()
            except OSError:
                pass

    def prune_stale_epochs(self, min_epoch: int) -> None:
        with self._inbox_cond:
            stale = [k for k in self._inbox if k[0] < min_epoch]
            for k in stale:
                self._inbox.pop(k, None)

    def _get_or_connect(
        self,
        host: str,
        port: int,
        timeout_s: float,
    ) -> tuple[socket.socket, int | None]:
        key = (host, int(port))
        with self._out_lock:
            existing = self._outbound.get(key)
            if existing is not None:
                return existing

        sock = socket.create_connection(key, timeout=timeout_s)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(timeout_s)
        ibv_sess: int | None = None
        if self._ibv_lib is not None:
            sess_ptr = self._ibv_lib.libra_ibv_session_from_fd(
                sock.fileno(),
                self.ib_device.encode("utf-8"),
                self.ib_port,
                self.gid_index,
                self.chunk_bytes + _RING_WIRE_HDR.size,
                max(1000, int(timeout_s * 1000)),
            )
            if not sess_ptr:
                sock.close()
                raise ConnectionError(f"failed to establish libibverbs RC QP to {host}:{port}")
            ibv_sess = int(sess_ptr)

        with self._out_lock:
            raced = self._outbound.get(key)
            if raced is not None:
                if ibv_sess and self._ibv_lib is not None:
                    self._ibv_lib.libra_ibv_session_close(ctypes.c_void_p(ibv_sess))
                sock.close()
                return raced
            self._outbound[key] = (sock, ibv_sess)
            return sock, ibv_sess

    def send_shard(
        self,
        *,
        peer: RingMemberEndpoint,
        epoch: int,
        exchange_seq: int,
        chunk_idx: int,
        step_seq: int,
        tx_tensor: torch.Tensor,
        nbytes: int,
        timeout_s: float,
    ) -> None:
        hdr = _RING_WIRE_HDR.pack(
            _RING_WIRE_MAGIC,
            int(epoch),
            int(exchange_seq),
            int(chunk_idx),
            int(step_seq),
            int(nbytes),
        )
        try:
            sock, ibv_sess = self._get_or_connect(peer.data_host, peer.data_port, timeout_s)
            if ibv_sess is not None and self._ibv_lib is not None:
                # Zero-copy in Python: pass `tx_tensor.data_ptr()` straight into C
                # while ctypes releases the GIL across all 8 GPU worker threads.
                hdr_buf = ctypes.create_string_buffer(hdr, len(hdr))
                rc = int(
                    self._ibv_lib.libra_ibv_send_header_and_body(
                        ctypes.c_void_p(ibv_sess),
                        ctypes.cast(hdr_buf, ctypes.c_void_p),
                        ctypes.c_size_t(len(hdr)),
                        ctypes.c_void_p(tx_tensor.data_ptr()),
                        ctypes.c_size_t(nbytes),
                        ctypes.c_int(max(500, int(timeout_s * 1000))),
                    )
                )
                if rc != 0:
                    raise ConnectionError(f"libibverbs RC QP send failed (rc={rc})")
            else:
                sock.settimeout(timeout_s)
                sock.sendall(hdr)
                raw_view = memoryview(tx_tensor.view(torch.uint8).numpy())[:nbytes]
                sock.sendall(raw_view)
        except Exception:
            self.invalidate_peer(peer.data_host, peer.data_port)
            raise

    def wait_and_copy_shard_into(
        self,
        *,
        epoch: int,
        exchange_seq: int,
        chunk_idx: int,
        step_seq: int,
        rx_tensor: torch.Tensor,
        expected_nbytes: int,
        descriptor: HostPinnedRingDescriptor,
        timeout_s: float,
    ) -> bool:
        key = (int(epoch), int(exchange_seq), int(chunk_idx), int(step_seq))
        deadline = time.monotonic() + timeout_s
        raw: bytes | None = None
        with self._inbox_cond:
            while not self._stop.is_set():
                if descriptor.aborted:
                    return False
                # If a peer is already sending frames from a newer consensus
                # epoch, abort this stale attempt immediately to resync.
                if self._highest_seen_epoch > epoch:
                    descriptor.abort()
                    return False
                if key in self._inbox:
                    raw = self._inbox.pop(key)
                    break
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return False
                self._inbox_cond.wait(timeout=min(rem, 0.02))

        if raw is None:
            return False
        if len(raw) != expected_nbytes:
            raise ValueError(
                f"ring shard size mismatch at {key}: got {len(raw)}B, expected {expected_nbytes}B"
            )
        ctypes.memmove(rx_tensor.data_ptr(), raw, expected_nbytes)
        return True

    def _accept_loop(self) -> None:
        assert self._sock is not None
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            th = threading.Thread(
                target=self._recv_loop,
                args=(conn,),
                name="libra-ring-data-recv",
                daemon=True,
            )
            self._conn_threads.add(th)
            th.start()

    def _recv_loop(self, conn: socket.socket) -> None:
        ibv_sess: int | None = None
        try:
            with conn:
                if self._ibv_lib is not None:
                    sess_ptr = self._ibv_lib.libra_ibv_session_from_fd(
                        conn.fileno(),
                        self.ib_device.encode("utf-8"),
                        self.ib_port,
                        self.gid_index,
                        self.chunk_bytes + _RING_WIRE_HDR.size,
                        5000,
                    )
                    if not sess_ptr:
                        return
                    ibv_sess = int(sess_ptr)
                    while not self._stop.is_set():
                        next_len = ctypes.c_uint64(0)
                        if self._ibv_lib.libra_ibv_peek_next_len(ctypes.c_void_p(ibv_sess), ctypes.byref(next_len), 500) != 0:
                            continue
                        total = int(next_len.value)
                        if total < _RING_WIRE_HDR.size:
                            break
                        frame_buf = ctypes.create_string_buffer(total)
                        rc = int(
                            self._ibv_lib.libra_ibv_recv_body(
                                ctypes.c_void_p(ibv_sess),
                                ctypes.cast(frame_buf, ctypes.c_void_p),
                                ctypes.c_size_t(total),
                                5000,
                            )
                        )
                        if rc != 0:
                            break
                        raw_frame = frame_buf.raw
                        magic, epoch, ex_seq, c_idx, s_seq, nbytes = _RING_WIRE_HDR.unpack(
                            raw_frame[: _RING_WIRE_HDR.size]
                        )
                        if magic != _RING_WIRE_MAGIC or nbytes != total - _RING_WIRE_HDR.size:
                            break
                        self._deliver_frame(epoch, ex_seq, c_idx, s_seq, raw_frame[_RING_WIRE_HDR.size :])
                else:
                    hdr_buf = bytearray(_RING_WIRE_HDR.size)
                    hdr_view = memoryview(hdr_buf)
                    conn.settimeout(1.0)
                    while not self._stop.is_set():
                        try:
                            _recv_exact_into(conn, hdr_view)
                        except socket.timeout:
                            continue
                        except (ConnectionError, OSError):
                            break
                        magic, epoch, ex_seq, c_idx, s_seq, nbytes = _RING_WIRE_HDR.unpack(hdr_buf)
                        if magic != _RING_WIRE_MAGIC:
                            break
                        conn.settimeout(10.0)
                        body = bytearray(nbytes)
                        try:
                            _recv_exact_into(conn, memoryview(body))
                        except (ConnectionError, OSError):
                            break
                        conn.settimeout(1.0)
                        self._deliver_frame(epoch, ex_seq, c_idx, s_seq, bytes(body))
        finally:
            if ibv_sess is not None and self._ibv_lib is not None:
                self._ibv_lib.libra_ibv_session_close(ctypes.c_void_p(ibv_sess))
            self._conn_threads.discard(threading.current_thread())

    def _deliver_frame(
        self,
        epoch: int,
        exchange_seq: int,
        chunk_idx: int,
        step_seq: int,
        payload: bytes,
    ) -> None:
        with self._inbox_cond:
            if epoch > self._highest_seen_epoch:
                self._highest_seen_epoch = epoch
            self._inbox[(int(epoch), int(exchange_seq), int(chunk_idx), int(step_seq))] = payload
            self._inbox_cond.notify_all()


class DecoupledRingAllReduceTransport:
    """Libra's decoupled inter-replica Ring AllReduce transport (§6, Appendix C).

    Implements the `GradientTransport` protocol for `InterReplicaGradientDomain`
    without touching `torch.distributed` or rebuilding NCCL communicators:
    * CPU control agent updates a host-pinned ring descriptor at exchange
      boundaries;
    * Tensors are split into fixed 16 MB chunks with bounded inflight pipelining
      for congestion control;
    * Each chunk launches the 2-SM Ring ReduceScatter + AllGather kernel while
      the CPU/RDMA pump drives persistent peer-to-peer transfers;
    * If a peer leaves or crashes mid-exchange, the control plane rewires the
      ring and surviving nodes transparently complete the reduction on the new
      membership epoch without hanging.
    """

    decoupled_self_managed: bool = True

    def __init__(
        self,
        *,
        member_id: str,
        consensus_host: str,
        consensus_port: int,
        data_bind_host: str = "127.0.0.1",
        data_public_host: str = "",
        data_port: int = 0,
        role: str = "core",
        authkey: str = "",
        chunk_bytes: int = DEFAULT_CHUNK_BYTES,
        max_inflight_chunks: int = 2,
        heartbeat_interval_s: float = 0.2,
        step_timeout_s: float = 5.0,
        max_membership_retries: int = 4,
        use_ibverbs: bool | str = "auto",
        ib_device: str = "auto",
        ib_port: int = 1,
        gid_index: int = 0,
    ):
        if chunk_bytes <= 0:
            raise ValueError("chunk_bytes must be positive")
        if max_inflight_chunks <= 0:
            raise ValueError("max_inflight_chunks must be positive")
        self.member_id = member_id
        self.chunk_bytes = int(chunk_bytes)
        self.max_inflight_chunks = int(max_inflight_chunks)
        self.step_timeout_s = float(step_timeout_s)
        self.max_membership_retries = max(1, int(max_membership_retries))

        self.data_server = RingPeerChannelServer(
            host=data_bind_host,
            port=data_port,
            use_ibverbs=use_ibverbs,
            ib_device=ib_device,
            ib_port=ib_port,
            gid_index=gid_index,
            chunk_bytes=self.chunk_bytes,
        )
        bound_host, bound_port = self.data_server.start()
        advertised_host = data_public_host or bound_host

        self.control_agent = ReplicaControlAgent(
            member_id=member_id,
            consensus_host=consensus_host,
            consensus_port=consensus_port,
            data_host=advertised_host,
            data_port=bound_port,
            role=role,
            authkey=authkey,
            heartbeat_interval_s=heartbeat_interval_s,
        )
        self.kernel_executor = TwoSMRingKernelExecutor()
        self._slots = deque(
            _PipelineSlot(descriptor=HostPinnedRingDescriptor())
            for _ in range(self.max_inflight_chunks)
        )
        self._exchange_counter = 0
        self._exchange_lock = threading.Lock()
        self._started = False

    def start(self, *, insert_after: str | None = None) -> RingRoutingSnapshot:
        snap = self.control_agent.join(insert_after=insert_after)
        self._started = True
        return snap

    def close(self) -> None:
        self._started = False
        self.control_agent.leave()
        self.data_server.close()

    @property
    def kernel_backend(self) -> str:
        return self.kernel_executor.backend_name

    @property
    def data_channel_backend(self) -> str:
        return "ibverbs_rc_qp" if self.data_server.uses_ibverbs else "tcp_pinned_memory"

    def current_routing(self) -> RingRoutingSnapshot:
        return self.control_agent.current_routing()

    def exchange(
        self,
        local: torch.Tensor,
        *,
        group=None,
        average: bool = False,
        exchange_seq: int | None = None,
    ) -> torch.Tensor:
        del group  # Decoupled ring never touches torch.distributed process groups.
        if not self._started:
            self.start()

        with self._exchange_lock:
            if exchange_seq is None:
                self._exchange_counter += 1
                ex_seq = self._exchange_counter
            else:
                ex_seq = int(exchange_seq)
                self._exchange_counter = max(self._exchange_counter, ex_seq)

            orig_shape = local.shape
            flat_source = local.detach().contiguous().view(-1)
            total_elems = flat_source.numel()
            if total_elems == 0:
                return local.clone()

            elem_size = max(1, flat_source.element_size())
            chunk_elems = max(1, self.chunk_bytes // elem_size)
            output_flat = torch.empty_like(flat_source)

            # Congestion control via fixed-size 16 MB chunk pipelining bounded
            # by `max_inflight_chunks` reusable pinned-memory slots.
            chunks = [
                (idx, start, min(start + chunk_elems, total_elems))
                for idx, start in enumerate(range(0, total_elems, chunk_elems))
            ]
            for chunk_idx, start, stop in chunks:
                slot = self._slots[chunk_idx % len(self._slots)]
                reduced_slice = self._exchange_single_chunk_with_recovery(
                    source_slice=flat_source[start:stop],
                    slot=slot,
                    exchange_seq=ex_seq,
                    chunk_idx=chunk_idx,
                    average=average,
                )
                output_flat[start:stop].copy_(reduced_slice)

            return output_flat.view(orig_shape)

    def _exchange_single_chunk_with_recovery(
        self,
        *,
        source_slice: torch.Tensor,
        slot: _PipelineSlot,
        exchange_seq: int,
        chunk_idx: int,
        average: bool,
    ) -> torch.Tensor:
        last_err: Exception | None = None
        sync_from_consensus = chunk_idx == 0

        for attempt in range(self.max_membership_retries + 1):
            routing = self.control_agent.refresh_pinned_descriptor(
                slot.descriptor,
                sync=sync_from_consensus or attempt > 0,
            )
            # If the data server already observed traffic from a newer consensus
            # epoch, immediately pull that epoch before launching the kernel.
            highest_seen = self.data_server.highest_seen_epoch
            if highest_seen > routing.membership_epoch:
                routing = self.control_agent.wait_for_epoch(highest_seen, timeout_s=1.0)
                slot.descriptor.update_topology(
                    ring_size=routing.ring_size,
                    ring_index=routing.ring_index,
                    prev_rank=routing.prev_member.numeric_rank,
                    next_rank=routing.next_member.numeric_rank,
                    membership_epoch=routing.membership_epoch,
                )

            self.data_server.prune_stale_epochs(routing.membership_epoch)
            n = routing.ring_size
            if n <= 1:
                out = source_slice.clone()
                return out

            orig_len = source_slice.numel()
            align = 4 * n
            padded_len = ((orig_len + align - 1) // align) * align
            shard_elems = padded_len // n
            shard_bytes = shard_elems * source_slice.element_size()

            work_buf = torch.zeros(
                padded_len,
                dtype=source_slice.dtype,
                device=source_slice.device,
            )
            work_buf[:orig_len].copy_(source_slice)

            tx_staging, rx_staging = slot.ensure_staging(
                shard_elems,
                source_slice.dtype,
                pin_memory=work_buf.is_cuda,
            )
            scale = (1.0 / float(n)) if average else 1.0

            self.control_agent.bind_inflight_exchange(slot.descriptor, routing)
            try:
                kernel_handle = self.kernel_executor.launch_async(
                    data_buf=work_buf,
                    tx_staging_buf=tx_staging,
                    rx_staging_buf=rx_staging,
                    descriptor=slot.descriptor,
                    shard_elems=shard_elems,
                    final_scale=scale,
                    timeout_s=self.step_timeout_s,
                )
                pump_ok, pump_err = self._drive_ring_steps(
                    routing=routing,
                    descriptor=slot.descriptor,
                    tx_staging=tx_staging,
                    rx_staging=rx_staging,
                    shard_bytes=shard_bytes,
                    exchange_seq=exchange_seq,
                    chunk_idx=chunk_idx,
                )
                if not pump_ok:
                    slot.descriptor.abort()
                status = kernel_handle.wait()
            finally:
                self.control_agent.clear_inflight_exchange(slot.descriptor)

            if pump_ok and status == RING_STATUS_OK:
                return work_buf[:orig_len]

            # Attempt recovery when a peer left or crashed and consensus moves
            # the surviving ring to a fresh membership epoch.
            if status == RING_STATUS_TIMEOUT:
                last_err = RingKernelTimeoutError(
                    f"2-SM ring kernel timed out on member={self.member_id} epoch={routing.membership_epoch}"
                )
            elif status == RING_STATUS_ABORTED:
                last_err = pump_err or RingKernelAbortedError(
                    f"2-SM ring kernel aborted on epoch transition (epoch={routing.membership_epoch})"
                )
            else:
                last_err = pump_err or RuntimeError(f"ring kernel failed with status={status}")

            self.data_server.invalidate_peer(routing.prev_member.data_host, routing.prev_member.data_port)
            self.data_server.invalidate_peer(routing.next_member.data_host, routing.next_member.data_port)
            self.control_agent.wait_for_epoch(
                routing.membership_epoch + 1,
                timeout_s=min(self.step_timeout_s, 1.5),
            )

        assert last_err is not None
        raise last_err

    def _drive_ring_steps(
        self,
        *,
        routing: RingRoutingSnapshot,
        descriptor: HostPinnedRingDescriptor,
        tx_staging: torch.Tensor,
        rx_staging: torch.Tensor,
        shard_bytes: int,
        exchange_seq: int,
        chunk_idx: int,
    ) -> tuple[bool, Exception | None]:
        total_steps = 2 * (routing.ring_size - 1)
        for step in range(total_steps):
            seq = step + 1
            deadline = time.monotonic() + self.step_timeout_s
            while descriptor.tx_ready_seq < seq:
                if descriptor.aborted or descriptor.status < 0:
                    return False, None
                if time.monotonic() > deadline:
                    return False, RingKernelTimeoutError(
                        f"timed out waiting for kernel tx_ready_seq={seq}"
                    )
                time.sleep(0.0001)

            try:
                self.data_server.send_shard(
                    peer=routing.next_member,
                    epoch=routing.membership_epoch,
                    exchange_seq=exchange_seq,
                    chunk_idx=chunk_idx,
                    step_seq=seq,
                    tx_tensor=tx_staging,
                    nbytes=shard_bytes,
                    timeout_s=self.step_timeout_s,
                )
                got = self.data_server.wait_and_copy_shard_into(
                    epoch=routing.membership_epoch,
                    exchange_seq=exchange_seq,
                    chunk_idx=chunk_idx,
                    step_seq=seq,
                    rx_tensor=rx_staging,
                    expected_nbytes=shard_bytes,
                    descriptor=descriptor,
                    timeout_s=self.step_timeout_s,
                )
                if not got:
                    return False, RingKernelTimeoutError(
                        f"timed out waiting for incoming shard step={seq} from {routing.prev_member.member_id}"
                    )
            except Exception as exc:
                return False, exc

            descriptor.publish_rx_ready(seq)
        return True, None
