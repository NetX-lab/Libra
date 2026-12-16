"""Load-balanced P2P RDMA & host-memory live state transport with async snapshots.

Implements Libra's Non-Blocking Joining state plane (§4.4, §6, Appendix D):
* Immutable in-memory snapshots over CPU host memory (zero disk checkpoints);
* Per-step asynchronous overlapped snapshot staging (`AsyncSnapshotManager`) using
  dedicated non-blocking CUDA D2H copy streams + background preparation futures so
  active training steps never stall waiting for snapshot materialization;
* P2P RDMA over CPU host memory via persistent/ephemeral `libibverbs` Reliable-Connected
  (RC) Queue Pairs (`csrc/libra_ibverbs.c`) when active InfiniBand/RoCE NICs are
  present (`transport="auto"`), avoiding GPU collective network contention, with
  automatic zero-copy `TCP_NODELAY` host-memory fallback;
* Load-balanced P2P donor selection across Core DP replicas (`DonorLoadBalancer`,
  `assign_load_balanced_donor_lanes`, `receive_live_state_load_balanced`) so concurrent
  joining Hybrid replicas distribute state-reload bandwidth evenly (`|H_i| <= ceil(N_h / N_c)`).
"""
from __future__ import annotations

import concurrent.futures
import copy
import ctypes
import hashlib
import io
import json
import os
import secrets
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Sequence
from urllib.parse import urlparse

import torch

from RL_Framework.infra.elastic.decoupled_ring_transport import LibIbverbsRuntime

_FRAME = struct.Struct("!Q")
_CHUNK = 16 * 1024 * 1024
_RDMA_UPGRADE_BIT = 1 << 63
_LEN_MASK = _RDMA_UPGRADE_BIT - 1
_QUERY_LOAD_PREFIX = "__query_load__"
_RDMA_REQ_PREFIX = "rdma:"


def _read(sock: socket.socket, count: int) -> bytearray:
    result = bytearray(count)
    view = memoryview(result)
    offset = 0
    while offset < count:
        received = sock.recv_into(view[offset:])
        if not received:
            raise ConnectionError("live state stream ended early")
        offset += received
    return result


def _read_into_view(sock: socket.socket, view: memoryview) -> None:
    offset = 0
    total = len(view)
    while offset < total:
        received = sock.recv_into(view[offset:])
        if not received:
            raise ConnectionError("live state tensor stream ended early")
        offset += received


def _pack_tree(value: Any, tensors: list[torch.Tensor]) -> tuple[str, Any]:
    if isinstance(value, torch.Tensor):
        index = len(tensors)
        cpu_tensor = value.detach().cpu().contiguous()
        tensors.append(cpu_tensor)
        return ("tensor", index)
    if isinstance(value, dict):
        return ("dict", [(_pack_tree(k, tensors), _pack_tree(v, tensors)) for k, v in value.items()])
    if isinstance(value, (list, tuple)):
        return ("tuple" if isinstance(value, tuple) else "list", [_pack_tree(v, tensors) for v in value])
    return ("value", value)


def _unpack_tree(node: tuple[str, Any], tensors: Sequence[torch.Tensor]) -> Any:
    kind, value = node
    if kind == "tensor":
        return tensors[value]
    if kind == "dict":
        return {_unpack_tree(k, tensors): _unpack_tree(v, tensors) for k, v in value}
    if kind in ("tuple", "list"):
        result = [_unpack_tree(v, tensors) for v in value]
        return tuple(result) if kind == "tuple" else result
    return value


@dataclass
class _PreparedSnapshot:
    """Pre-packed immutable CPU host-memory snapshot ready for zero-copy RDMA/TCP."""

    metadata_blob: bytes
    tensors: tuple[torch.Tensor, ...]
    total_bytes: int
    created_at: float = field(default_factory=time.monotonic)

    @classmethod
    def from_payload(cls, payload: Any) -> "_PreparedSnapshot":
        tensors: list[torch.Tensor] = []
        tree = _pack_tree(payload, tensors)
        tensor_specs = [
            (
                str(t.dtype).removeprefix("torch."),
                tuple(int(d) for d in t.shape),
                int(t.numel() * t.element_size()),
            )
            for t in tensors
        ]
        metadata = {
            "tree": tree,
            "tensors": [(dtype_name, shape) for dtype_name, shape, _ in tensor_specs],
            "tensor_nbytes": [nbytes for _, _, nbytes in tensor_specs],
        }
        buffer = io.BytesIO()
        torch.save(metadata, buffer)
        blob = buffer.getvalue()
        total_bytes = len(blob) + sum(nbytes for _, _, nbytes in tensor_specs)
        return cls(
            metadata_blob=blob,
            tensors=tuple(tensors),
            total_bytes=total_bytes,
        )


def _list_active_rdma_nics() -> list[str]:
    if not os.path.isdir("/dev/infiniband") or not os.path.exists("/sys/class/infiniband"):
        return []
    hca_env = os.environ.get("NCCL_IB_HCA", "").strip()
    prefixes = [p.strip() for p in hca_env.lstrip("^=").split(",") if p.strip()] if hca_env and not hca_env.startswith("^") else []
    active: list[str] = []
    try:
        for name in sorted(os.listdir("/sys/class/infiniband")):
            if prefixes and not any(name.startswith(pref) for pref in prefixes):
                continue
            ports_dir = f"/sys/class/infiniband/{name}/ports"
            if not os.path.isdir(ports_dir):
                continue
            for port_name in sorted(os.listdir(ports_dir)):
                state_path = f"{ports_dir}/{port_name}/state"
                try:
                    with open(state_path, encoding="utf-8") as handle:
                        if "ACTIVE" in handle.read():
                            active.append(name)
                            break
                except OSError:
                    continue
    except OSError:
        return []
    return active


def _resolve_affined_rdma_device(rdma_device: str, lane_hint: int | None = None) -> str:
    dev = str(rdma_device or "auto").strip()
    if dev and dev.lower() != "auto":
        return dev
    nics = _list_active_rdma_nics()
    if not nics:
        return "auto"
    if lane_hint is None:
        if torch.cuda.is_available():
            try:
                lane_hint = int(torch.cuda.current_device())
            except Exception:
                lane_hint = int(os.environ.get("LOCAL_RANK", "0") or 0)
        else:
            lane_hint = int(os.environ.get("LOCAL_RANK", "0") or 0)
    local_world = max(len(nics), int(os.environ.get("LOCAL_WORLD_SIZE", "8") or 8))
    idx = ((int(lane_hint) % local_world) * len(nics)) // local_world
    return nics[min(len(nics) - 1, max(0, idx))]


def _should_enable_ibverbs(transport: str | bool) -> bool:
    if isinstance(transport, bool):
        return transport
    mode = str(transport or "auto").strip().lower()
    if mode in {"rdma", "ibverbs", "true", "1", "yes"}:
        return True
    if mode in {"tcp", "false", "0", "no"}:
        return False
    return LibIbverbsRuntime.is_hardware_available()


class LiveStateServer:
    """In-memory P2P RDMA / zero-copy TCP server for live model & optimizer snapshots."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        advertised_host: str | None = None,
        *,
        transport: str | bool = "auto",
        rdma_device: str = "auto",
        rdma_ib_port: int = 1,
        rdma_gid_index: int = 0,
        chunk_bytes: int = _CHUNK,
        lane_hint: int | None = None,
    ):
        self._snapshots: dict[str, _PreparedSnapshot | concurrent.futures.Future[_PreparedSnapshot]] = {}
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._transport = transport
        self._rdma_device = _resolve_affined_rdma_device(rdma_device, lane_hint=lane_hint)
        self._rdma_ib_port = int(rdma_ib_port)
        self._rdma_gid_index = int(rdma_gid_index)
        self._chunk_bytes = max(64 * 1024, int(chunk_bytes))

        self._active_transfers = 0
        self._completed_transfers = 0
        self._bytes_transferred = 0
        self._last_transport_mode = "idle"

        self._sock = socket.socket()
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((host, 0))
        self._sock.listen()
        self._sock.settimeout(0.2)
        self.host = advertised_host or self._default_advertised_host()
        self.port = self._sock.getsockname()[1]
        # Pre-load libibverbs C runtime at server startup so the first joining Hybrid
        # never pays shared-library compilation latency on its recovery critical path.
        self._resolve_ibv_lib()
        self._thread = threading.Thread(target=self._serve, name="libra-live-state-srv", daemon=True)
        self._thread.start()

    @staticmethod
    def _default_advertised_host() -> str:
        env_host = os.environ.get("SLURMD_NODENAME") or ""
        if env_host:
            return env_host
        try:
            return socket.gethostbyname(socket.gethostname())
        except OSError:
            return "127.0.0.1"

    def _resolve_ibv_lib(self) -> ctypes.CDLL | None:
        if not _should_enable_ibverbs(self._transport):
            return None
        return LibIbverbsRuntime.load()

    @property
    def active_transfers(self) -> int:
        with self._lock:
            return self._active_transfers

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "host": self.host,
                "port": self.port,
                "num_snapshots": len(self._snapshots),
                "active_transfers": self._active_transfers,
                "completed_transfers": self._completed_transfers,
                "bytes_transferred": self._bytes_transferred,
                "last_transport_mode": self._last_transport_mode,
                "rdma_capable": self._resolve_ibv_lib() is not None,
            }

    def publish(self, payload: Any) -> str:
        token = secrets.token_hex(24)
        prepared = payload if isinstance(payload, _PreparedSnapshot) else _PreparedSnapshot.from_payload(payload)
        with self._lock:
            self._snapshots[token] = prepared
        return f"ehp://{self.host}:{self.port}/{token}"

    def publish_future(
        self,
        future: concurrent.futures.Future[_PreparedSnapshot],
        *,
        token: str | None = None,
    ) -> str:
        """Publish an in-flight async snapshot capability URL immediately without stalling."""
        tok = token or secrets.token_hex(24)
        with self._lock:
            self._snapshots[tok] = future
        return f"ehp://{self.host}:{self.port}/{tok}"

    def has_snapshot(self, uri: str) -> bool:
        token = urlparse(uri).path.lstrip("/")
        with self._lock:
            return token in self._snapshots

    def release(self, uri: str) -> None:
        token = urlparse(uri).path.lstrip("/")
        with self._lock:
            self._snapshots.pop(token, None)

    def close(self) -> None:
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2)
        with self._lock:
            self._snapshots.clear()

    def _serve(self) -> None:
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            threading.Thread(target=self._send, args=(conn,), daemon=True).start()

    def _resolve_snapshot(self, token: str, timeout: float) -> _PreparedSnapshot | None:
        with self._lock:
            entry = self._snapshots.get(token)
        if entry is None:
            return None
        if isinstance(entry, _PreparedSnapshot):
            return entry
        # Wait for the overlapped async D2H snapshot future to finish materializing.
        prepared = entry.result(timeout=timeout)
        with self._lock:
            if self._snapshots.get(token) is entry:
                self._snapshots[token] = prepared
        return prepared

    def _send(self, conn: socket.socket) -> None:
        with conn:
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            conn.settimeout(300)
            try:
                (length,) = _FRAME.unpack(_read(conn, _FRAME.size))
                if length > 512:
                    raise ValueError("invalid state capability")
                raw_request = _read(conn, length).decode("utf-8")

                if raw_request == _QUERY_LOAD_PREFIX:
                    body = json.dumps(self.stats()).encode("utf-8")
                    conn.sendall(_FRAME.pack(len(body)))
                    conn.sendall(body)
                    return

                wants_rdma = False
                token = raw_request
                if raw_request.startswith(_RDMA_REQ_PREFIX):
                    wants_rdma = True
                    token = raw_request[len(_RDMA_REQ_PREFIX) :]

                prepared = self._resolve_snapshot(token, timeout=300.0)
                if prepared is None:
                    conn.sendall(_FRAME.pack(0))
                    return

                ibv_lib = self._resolve_ibv_lib() if wants_rdma else None
                use_rdma = ibv_lib is not None

                with self._lock:
                    self._active_transfers += 1
                try:
                    blob = prepared.metadata_blob
                    framed_len = (len(blob) | _RDMA_UPGRADE_BIT) if use_rdma else len(blob)
                    conn.sendall(_FRAME.pack(framed_len))
                    conn.sendall(blob)

                    if use_rdma and ibv_lib is not None:
                        self._send_tensors_rdma(
                            conn,
                            ibv_lib,
                            prepared.tensors,
                            total_bytes=prepared.total_bytes,
                            timeout_s=300.0,
                        )
                    else:
                        self._send_tensors_tcp(conn, prepared.tensors)
                        with self._lock:
                            self._completed_transfers += 1
                            self._bytes_transferred += prepared.total_bytes
                            self._last_transport_mode = "tcp_host_memory"
                finally:
                    with self._lock:
                        self._active_transfers = max(0, self._active_transfers - 1)
            except (OSError, ValueError, TimeoutError, RuntimeError):
                return

    def _send_tensors_tcp(self, conn: socket.socket, tensors: Sequence[torch.Tensor]) -> None:
        chunk = self._chunk_bytes
        for tensor in tensors:
            flat = tensor.reshape(-1).view(torch.uint8)
            total = flat.numel()
            if total == 0:
                continue
            view = memoryview(flat.numpy())
            for offset in range(0, total, chunk):
                conn.sendall(view[offset : offset + chunk])

    def _send_tensors_rdma(
        self,
        conn: socket.socket,
        ibv_lib: ctypes.CDLL,
        tensors: Sequence[torch.Tensor],
        *,
        total_bytes: int,
        timeout_s: float,
    ) -> None:
        timeout_ms = max(1000, int(timeout_s * 1000))
        sess = ibv_lib.libra_ibv_session_from_fd(
            conn.fileno(),
            self._rdma_device.encode("utf-8"),
            self._rdma_ib_port,
            self._rdma_gid_index,
            self._chunk_bytes,
            timeout_ms,
        )
        if not sess:
            raise RuntimeError("LiveStateServer failed to initialize P2P libibverbs RC QP")
        try:
            for tensor in tensors:
                nbytes = tensor.numel() * tensor.element_size()
                if nbytes == 0:
                    continue
                rc = int(
                    ibv_lib.libra_ibv_send_bytes(
                        ctypes.c_void_p(sess),
                        ctypes.c_void_p(tensor.data_ptr()),
                        ctypes.c_size_t(nbytes),
                        ctypes.c_int(timeout_ms),
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"LiveStateServer P2P RDMA tensor send failed (rc={rc})")
            # Wait for client's 1-byte completion receipt, commit stats, and echo 1-byte receipt
            # before tearing down the mlx5 RC QP so `server.stats()` is strictly synchronized.
            ack = _read(conn, 1)
            if ack != b"\x01":
                raise RuntimeError("LiveStateServer did not receive P2P RDMA completion ACK")
            with self._lock:
                self._completed_transfers += 1
                self._bytes_transferred += int(total_bytes)
                self._last_transport_mode = "ibverbs_rc_qp"
            conn.sendall(b"\x01")
        finally:
            ibv_lib.libra_ibv_session_close(ctypes.c_void_p(sess))


_LAST_RECEIVE_STATS_LOCAL = threading.local()


def get_last_receive_stats() -> dict[str, Any]:
    """Return transport telemetry from the calling thread's latest `receive_live_state`."""
    return dict(getattr(_LAST_RECEIVE_STATS_LOCAL, "stats", {}) or {})


def query_donor_load(uri: str, timeout: float = 2.0) -> dict[str, Any]:
    """Query a `LiveStateServer` donor's active in-flight transfer load."""
    target = urlparse(uri)
    if target.scheme != "ehp":
        raise ValueError("not a live EHP state endpoint")
    with socket.create_connection((target.hostname, target.port), timeout=timeout) as conn:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        req = _QUERY_LOAD_PREFIX.encode("utf-8")
        conn.sendall(_FRAME.pack(len(req)))
        conn.sendall(req)
        (length,) = _FRAME.unpack(_read(conn, _FRAME.size))
        return json.loads(_read(conn, length).decode("utf-8"))


def receive_live_state(
    uri: str,
    timeout: float = 300,
    *,
    transport: str | bool = "auto",
    rdma_device: str = "auto",
    rdma_ib_port: int = 1,
    rdma_gid_index: int = 0,
    chunk_bytes: int = _CHUNK,
) -> Any:
    """Fetch a live CPU host-memory snapshot via P2P RDMA (`ibverbs` RC QP) or zero-copy TCP."""
    target = urlparse(uri)
    if target.scheme != "ehp":
        raise ValueError("not a live EHP state endpoint")
    t0 = time.monotonic()
    ibv_lib = LibIbverbsRuntime.load() if _should_enable_ibverbs(transport) else None
    chunk = max(64 * 1024, int(chunk_bytes))
    timeout_s = float(timeout or 300.0)
    timeout_ms = max(1000, int(timeout_s * 1000))

    with socket.create_connection((target.hostname, target.port), timeout=timeout or None) as conn:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if timeout:
            conn.settimeout(timeout_s)
        raw_token = target.path.lstrip("/")
        wire_token = f"{_RDMA_REQ_PREFIX}{raw_token}" if ibv_lib is not None else raw_token
        encoded_token = wire_token.encode("utf-8")
        conn.sendall(_FRAME.pack(len(encoded_token)))
        conn.sendall(encoded_token)

        (framed_length,) = _FRAME.unpack(_read(conn, _FRAME.size))
        use_rdma = bool(framed_length & _RDMA_UPGRADE_BIT)
        length = framed_length & _LEN_MASK
        if not length:
            raise RuntimeError("live state snapshot expired or capability is invalid")

        meta_bytes = _read(conn, length)
        metadata = torch.load(io.BytesIO(meta_bytes), weights_only=False)
        tensors: list[torch.Tensor] = []
        total_tensor_bytes = 0

        if use_rdma:
            if ibv_lib is None:
                raise RuntimeError("server negotiated P2P RDMA upgrade without local libibverbs runtime")
            resolved_dev = _resolve_affined_rdma_device(rdma_device)
            sess = ibv_lib.libra_ibv_session_from_fd(
                conn.fileno(),
                resolved_dev.encode("utf-8"),
                int(rdma_ib_port),
                int(rdma_gid_index),
                chunk,
                timeout_ms,
            )
            if not sess:
                raise RuntimeError("client failed to initialize P2P libibverbs RC QP for state recovery")
            try:
                for dtype_name, shape in metadata["tensors"]:
                    tensor = torch.empty(shape, dtype=getattr(torch, dtype_name), device="cpu")
                    nbytes = tensor.numel() * tensor.element_size()
                    total_tensor_bytes += nbytes
                    if nbytes > 0:
                        next_len = ctypes.c_uint64(0)
                        if (
                            ibv_lib.libra_ibv_peek_next_len(
                                ctypes.c_void_p(sess),
                                ctypes.byref(next_len),
                                timeout_ms,
                            )
                            != 0
                        ):
                            raise TimeoutError("timed out waiting for P2P RDMA snapshot tensor header")
                        if int(next_len.value) != nbytes:
                            raise RuntimeError(
                                f"P2P RDMA snapshot tensor size mismatch: {int(next_len.value)} != {nbytes}"
                            )
                        rc = int(
                            ibv_lib.libra_ibv_recv_body(
                                ctypes.c_void_p(sess),
                                ctypes.c_void_p(tensor.data_ptr()),
                                ctypes.c_size_t(nbytes),
                                timeout_ms,
                            )
                        )
                        if rc != 0:
                            raise RuntimeError(f"P2P RDMA snapshot tensor recv failed (rc={rc})")
                    tensors.append(tensor)
                conn.sendall(b"\x01")
                _ = _read(conn, 1)
            finally:
                ibv_lib.libra_ibv_session_close(ctypes.c_void_p(sess))
            mode = "ibverbs_rc_qp"
        else:
            for dtype_name, shape in metadata["tensors"]:
                tensor = torch.empty(shape, dtype=getattr(torch, dtype_name), device="cpu")
                flat = tensor.reshape(-1).view(torch.uint8)
                nbytes = flat.numel()
                total_tensor_bytes += nbytes
                if nbytes > 0:
                    view = memoryview(flat.numpy())
                    for offset in range(0, nbytes, chunk):
                        count = min(chunk, nbytes - offset)
                        _read_into_view(conn, view[offset : offset + count])
                tensors.append(tensor)
            mode = "tcp_host_memory"

    elapsed_s = max(1e-9, time.monotonic() - t0)
    _LAST_RECEIVE_STATS_LOCAL.stats = {
        "uri": uri,
        "transport_mode": mode,
        "metadata_bytes": length,
        "tensor_bytes": total_tensor_bytes,
        "total_bytes": length + total_tensor_bytes,
        "elapsed_s": elapsed_s,
    }
    return _unpack_tree(metadata["tree"], tensors)


class DonorLoadBalancer:
    """Balances P2P snapshot transfers evenly across Core DP replica donors (`|H_i| <= ceil(N_h / N_c)`)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._assigned_counts: dict[str, int] = {}

    def select_donor(
        self,
        donor_uris: Sequence[str],
        *,
        preferred_uri: str = "",
        probe_live_load: bool = False,
    ) -> str:
        candidates = [u for u in dict.fromkeys(donor_uris) if u]
        if not candidates:
            raise ValueError("donor_uris cannot be empty")
        if len(candidates) == 1:
            with self._lock:
                self._assigned_counts[candidates[0]] = self._assigned_counts.get(candidates[0], 0) + 1
            return candidates[0]

        live_loads: dict[str, int] = {}
        if probe_live_load:
            for uri in candidates:
                try:
                    info = query_donor_load(uri, timeout=0.5)
                    live_loads[uri] = int(info.get("active_transfers", 0))
                except Exception:
                    live_loads[uri] = 1_000_000

        with self._lock:
            def _score(uri: str) -> tuple[int, int, int]:
                live = live_loads.get(uri, 0)
                assigned = self._assigned_counts.get(uri, 0)
                not_preferred = 0 if (preferred_uri and uri == preferred_uri) else 1
                return (live, assigned, not_preferred)

            chosen = min(candidates, key=_score)
            self._assigned_counts[chosen] = self._assigned_counts.get(chosen, 0) + 1
            return chosen


def assign_load_balanced_donor_lanes(
    raw_lanes: Mapping[str, Mapping[str, str]],
    *,
    complete_core_ids: Sequence[str],
    all_core_ids: Sequence[str],
    replica_width: int,
) -> tuple[dict[str, dict[str, str]], dict[str, list[str]]]:
    """Map every `target_core_id` to a complete P2P donor, spreading load evenly across donors.

    * Each `core_id` that already holds a complete model + optimizer snapshot serves itself;
    * Any `core_id` without a local optimizer shard (e.g. non-root DP rank under un-replicated
      `DistributedOptimizer`) is round-robin balanced across `complete_core_ids`;
    * Returns `(lanes_by_core, donor_pool_by_lane)` where `donor_pool_by_lane[str(lane)]`
      lists all complete donor URIs for multi-Hybrid P2P failover and load balancing.
    """
    donors = [cid for cid in all_core_ids if cid in complete_core_ids and cid in raw_lanes]
    if not donors:
        donors = [cid for cid in all_core_ids if cid in raw_lanes]
    if not donors:
        raise ValueError("no valid donor core replicas available in snapshot receipts")

    donor_pool: dict[str, list[str]] = {
        str(lane): [str(raw_lanes[cid][str(lane)]) for cid in donors if str(lane) in raw_lanes[cid]]
        for lane in range(int(replica_width))
    }
    balanced_lanes: dict[str, dict[str, str]] = {}
    rr_idx = 0
    for cid in all_core_ids:
        if cid in donors:
            balanced_lanes[cid] = {str(k): str(v) for k, v in raw_lanes[cid].items()}
        else:
            donor_cid = donors[rr_idx % len(donors)]
            rr_idx += 1
            balanced_lanes[cid] = {str(k): str(v) for k, v in raw_lanes[donor_cid].items()}
    return balanced_lanes, donor_pool


def receive_live_state_load_balanced(
    donor_uris: Sequence[str],
    *,
    preferred_uri: str = "",
    worker_id: str = "",
    probe_live_load: bool = True,
    timeout: float = 300,
    transport: str | bool = "auto",
    rdma_device: str = "auto",
    rdma_ib_port: int = 1,
    rdma_gid_index: int = 0,
) -> tuple[Any, str]:
    """Fetch live state from a pool of equivalent Core DP donors with load balancing & failover.

    Returns `(payload, chosen_source_uri)`.
    """
    candidates = [u for u in dict.fromkeys(donor_uris) if u]
    if not candidates:
        raise ValueError("no donor URIs provided for P2P state recovery")

    if len(candidates) > 1 and worker_id:
        # Deterministic rotation by worker_id breaks ties when multiple Hybrid
        # replicas start recovery at the exact same millisecond.
        digest = int(hashlib.sha256(worker_id.encode("utf-8")).hexdigest()[:8], 16)
        shift = digest % len(candidates)
        candidates = candidates[shift:] + candidates[:shift]

    if probe_live_load and len(candidates) > 1:
        scored: list[tuple[int, int, str]] = []
        for idx, uri in enumerate(candidates):
            pref_rank = 0 if (preferred_uri and uri == preferred_uri) else 1
            try:
                info = query_donor_load(uri, timeout=0.5)
                load = int(info.get("active_transfers", 0))
            except Exception:
                load = 999_999
            scored.append((load, pref_rank * len(candidates) + idx, uri))
        scored.sort()
        ordered = [uri for _, _, uri in scored]
    elif preferred_uri and preferred_uri in candidates:
        ordered = [preferred_uri] + [u for u in candidates if u != preferred_uri]
    else:
        ordered = candidates

    last_err: Exception | None = None
    for uri in ordered:
        try:
            payload = receive_live_state(
                uri,
                timeout=timeout,
                transport=transport,
                rdma_device=rdma_device,
                rdma_ib_port=rdma_ib_port,
                rdma_gid_index=rdma_gid_index,
            )
            return payload, uri
        except Exception as exc:
            last_err = exc
            continue
    assert last_err is not None
    raise last_err


class AsyncSnapshotManager:
    """Overlaps per-step GPU->CPU host-memory snapshot capture with active training steps.

    At the end of each training step (immediately after `optimizer.step()`),
    `capture_step_async`:
    1. Stages any GPU tensors onto CPU pinned memory asynchronously on a dedicated
       non-blocking CUDA stream (`_copy_stream`) ordered after the current compute
       stream via a lightweight CUDA event;
    2. Hands off CUDA event synchronization + `_PreparedSnapshot` serialization to a
       single-worker background thread and immediately publishes a live `ehp://`
       capability URL via `LiveStateServer.publish_future(...)`;
    3. Retains only the `max_retained` most recent unpinned revisions so per-step
       snapshots consume bounded host RAM, while never evicting any revision pinned
       for an active/joining Hybrid worker;
    4. Exposes `wait_pending()` to fence before the *next* step's `optimizer.step()`
       mutates in-place GPU parameters or optimizer moments.
    """

    def __init__(
        self,
        server: LiveStateServer,
        *,
        max_retained: int = 2,
        pin_memory: bool = True,
    ):
        self.server = server
        self.max_retained = max(1, int(max_retained))
        self.pin_memory = bool(pin_memory)
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="libra-async-snap",
        )
        self._lock = threading.RLock()
        self._copy_streams: dict[torch.device, torch.cuda.Stream] = {}
        self._free_pinned_pools: list[list[torch.Tensor]] = []
        self._rev_pinned_buffers: dict[int, list[torch.Tensor]] = {}
        self._in_flight: dict[int, concurrent.futures.Future[_PreparedSnapshot]] = {}
        self._uris: dict[int, str] = {}
        self._pinned_revisions: set[int] = set()
        self._history_order: list[int] = []
        self._last_capture_metrics: dict[str, Any] = {}
        self._closed = False

    def _get_copy_stream(self, device: torch.device) -> torch.cuda.Stream:
        with self._lock:
            stream = self._copy_streams.get(device)
            if stream is None:
                stream = torch.cuda.Stream(device=device)
                self._copy_streams[device] = stream
            return stream

    @staticmethod
    def _collect_cuda_devices(value: Any, out: set[torch.device]) -> None:
        if isinstance(value, torch.Tensor):
            if value.is_cuda:
                out.add(value.device)
        elif isinstance(value, dict):
            for v in value.values():
                AsyncSnapshotManager._collect_cuda_devices(v, out)
        elif isinstance(value, (list, tuple)):
            for v in value:
                AsyncSnapshotManager._collect_cuda_devices(v, out)

    def _stage_to_cpu_async(
        self,
        value: Any,
        *,
        reuse_pool: list[torch.Tensor] | None,
        allocated_out: list[torch.Tensor],
        cursor: list[int],
    ) -> Any:
        if isinstance(value, torch.Tensor):
            src = value.detach()
            if src.is_cuda:
                src_contig = src if src.is_contiguous() else src.contiguous()
                use_pinned = self.pin_memory and torch.cuda.is_available()
                idx = cursor[0]
                cursor[0] = idx + 1
                dst = None
                if (
                    reuse_pool is not None
                    and idx < len(reuse_pool)
                    and reuse_pool[idx].shape == src_contig.shape
                    and reuse_pool[idx].dtype == src_contig.dtype
                ):
                    dst = reuse_pool[idx]
                if dst is None:
                    dst = torch.empty(
                        src_contig.shape,
                        dtype=src_contig.dtype,
                        device="cpu",
                        pin_memory=use_pinned,
                    )
                copy_stream = self._get_copy_stream(src_contig.device)
                with torch.cuda.stream(copy_stream):
                    dst.copy_(src_contig, non_blocking=use_pinned)
                allocated_out.append(dst)
                return dst
            return src.to(device="cpu", copy=True)
        if isinstance(value, dict):
            return {
                k: self._stage_to_cpu_async(
                    v,
                    reuse_pool=reuse_pool,
                    allocated_out=allocated_out,
                    cursor=cursor,
                )
                for k, v in value.items()
            }
        if isinstance(value, (list, tuple)):
            items = [
                self._stage_to_cpu_async(
                    v,
                    reuse_pool=reuse_pool,
                    allocated_out=allocated_out,
                    cursor=cursor,
                )
                for v in value
            ]
            return tuple(items) if isinstance(value, tuple) else items
        return copy.deepcopy(value)

    def capture_step_async(
        self,
        revision: int,
        state_supplier: Callable[[], dict[str, Any]],
        *,
        on_published: Callable[[int, str, dict[str, Any]], None] | None = None,
    ) -> str:
        """Enqueue an overlapped per-step snapshot and return its `ehp://` URI immediately."""
        rev = int(revision)
        with self._lock:
            if rev in self._uris and self.server.has_snapshot(self._uris[rev]):
                return self._uris[rev]
            pending_prev = list(self._in_flight.values())

        for fut in pending_prev:
            fut.result()

        with self._lock:
            self._evict_old_locked(reserve_for_new=True)
            reuse_pool = self._free_pinned_pools.pop() if self._free_pinned_pools else None

        t_enqueue_start = time.monotonic()
        raw_state = state_supplier()
        cuda_devs: set[torch.device] = set()
        if torch.cuda.is_available():
            self._collect_cuda_devices(raw_state, cuda_devs)

        done_events: list[torch.cuda.Event] = []
        allocated_buffers: list[torch.Tensor] = []
        if cuda_devs and torch.cuda.is_available():
            for dev in cuda_devs:
                ready_ev = torch.cuda.Event()
                ready_ev.record(torch.cuda.current_stream(dev))
                self._get_copy_stream(dev).wait_event(ready_ev)
            staged_state = self._stage_to_cpu_async(
                raw_state,
                reuse_pool=reuse_pool,
                allocated_out=allocated_buffers,
                cursor=[0],
            )
            for dev in cuda_devs:
                done_ev = torch.cuda.Event()
                done_ev.record(self._get_copy_stream(dev))
                done_events.append(done_ev)
        else:
            staged_state = self._stage_to_cpu_async(
                raw_state,
                reuse_pool=reuse_pool,
                allocated_out=allocated_buffers,
                cursor=[0],
            )
        enqueue_overhead_s = time.monotonic() - t_enqueue_start

        # Release references to GPU tensors immediately so the background thread only holds CPU buffers.
        del raw_state
        token = secrets.token_hex(24)
        expected_uri = f"ehp://{self.server.host}:{self.server.port}/{token}"

        def _finalize() -> _PreparedSnapshot:
            t_bg = time.monotonic()
            for ev in done_events:
                ev.synchronize()
            prepared = _PreparedSnapshot.from_payload(staged_state)
            bg_elapsed_s = time.monotonic() - t_bg
            metrics = {
                "revision": rev,
                "enqueue_overhead_s": enqueue_overhead_s,
                "background_finalize_s": bg_elapsed_s,
                "total_bytes": prepared.total_bytes,
                "reused_pinned_pool": reuse_pool is not None,
                "overlapped": True,
            }
            with self._lock:
                self._last_capture_metrics = metrics
                self._in_flight.pop(rev, None)
            if on_published is not None:
                try:
                    on_published(rev, expected_uri, metrics)
                except Exception:
                    pass
            return prepared

        with self._lock:
            fut = self._executor.submit(_finalize)
            uri = self.server.publish_future(fut, token=token)
            self._in_flight[rev] = fut
            self._uris[rev] = uri
            self._rev_pinned_buffers[rev] = allocated_buffers
            if rev not in self._history_order:
                self._history_order.append(rev)
            self._evict_old_locked()
        return uri

    def _evict_old_locked(self, *, reserve_for_new: bool = False) -> None:
        limit = max(0, self.max_retained - 1) if reserve_for_new else self.max_retained
        unpinned = [r for r in self._history_order if r not in self._pinned_revisions]
        while len(unpinned) > limit:
            victim = unpinned.pop(0)
            if victim in self._in_flight:
                continue
            self._history_order.remove(victim)
            uri = self._uris.pop(victim, None)
            if uri is not None:
                self.server.release(uri)
            bufs = self._rev_pinned_buffers.pop(victim, None)
            if bufs:
                self._free_pinned_pools.append(bufs)

    def pin_revision(self, revision: int) -> None:
        with self._lock:
            self._pinned_revisions.add(int(revision))

    def unpin_revision(self, revision: int) -> None:
        with self._lock:
            self._pinned_revisions.discard(int(revision))
            self._evict_old_locked()

    def get_uri(self, revision: int) -> str | None:
        with self._lock:
            uri = self._uris.get(int(revision))
            if uri is not None and self.server.has_snapshot(uri):
                return uri
            return None

    def wait_pending(self, revision: int | None = None, timeout: float | None = None) -> None:
        """Fence pending D2H snapshot DMA before in-place GPU parameter/Adam mutation."""
        with self._lock:
            if revision is not None:
                futs = [self._in_flight[int(revision)]] if int(revision) in self._in_flight else []
            else:
                futs = list(self._in_flight.values())
        for fut in futs:
            fut.result(timeout=timeout)

    def release_revision(self, revision: int) -> None:
        rev = int(revision)
        self.wait_pending(rev)
        with self._lock:
            self._pinned_revisions.discard(rev)
            if rev in self._history_order:
                self._history_order.remove(rev)
            uri = self._uris.pop(rev, None)
            if uri is not None:
                self.server.release(uri)
            bufs = self._rev_pinned_buffers.pop(rev, None)
            if bufs:
                self._free_pinned_pools.append(bufs)

    def release_all(self) -> None:
        self.wait_pending()
        with self._lock:
            for uri in list(self._uris.values()):
                self.server.release(uri)
            self._uris.clear()
            self._history_order.clear()
            self._pinned_revisions.clear()
            self._rev_pinned_buffers.clear()
            self._free_pinned_pools.clear()

    def last_metrics(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._last_capture_metrics)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.release_all()
        finally:
            self._executor.shutdown(wait=True, cancel_futures=False)
