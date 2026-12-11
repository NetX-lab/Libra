"""CPU asynchronous consensus control plane for decoupled inter-replica rings.

Implements Appendix C.1 & C.2 of the Libra paper:
* Maintains the active replica set via a lightweight consensus coordinator;
* Detects crashed or stalled replicas via heartbeat timeouts;
* Dynamically rewires the ring order on join/leave/failure in milliseconds;
* Refreshes each live worker's host-pinned ring descriptor at gradient-exchange
  boundaries (microsecond metadata edit) and immediately aborts any in-flight
  kernel polling a dead neighbor so the core pool never hangs.
"""

from __future__ import annotations

import json
import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable

from RL_Framework.infra.elastic.ring_kernel_ops import HostPinnedRingDescriptor


_FRAME_HDR = struct.Struct("!I")


def _send_json_frame(sock: socket.socket, obj: dict[str, object]) -> None:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    sock.sendall(_FRAME_HDR.pack(len(raw)) + raw)


def _recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    view = memoryview(buf)
    got = 0
    while got < n:
        chunk = sock.recv_into(view[got:])
        if chunk == 0:
            raise ConnectionError("control-plane socket closed")
        got += chunk
    return bytes(buf)


def _recv_json_frame(sock: socket.socket) -> dict[str, object]:
    (size,) = _FRAME_HDR.unpack(_recv_exact(sock, _FRAME_HDR.size))
    payload = _recv_exact(sock, size)
    return json.loads(payload.decode("utf-8"))


@dataclass(frozen=True)
class RingMemberEndpoint:
    """Identity and data-plane address of one replica participating in the ring."""

    member_id: str
    numeric_rank: int
    data_host: str
    data_port: int
    role: str = "core"
    joined_epoch: int = 0

    def to_dict(self) -> dict[str, object]:
        return {
            "member_id": self.member_id,
            "numeric_rank": int(self.numeric_rank),
            "data_host": self.data_host,
            "data_port": int(self.data_port),
            "role": self.role,
            "joined_epoch": int(self.joined_epoch),
        }

    @staticmethod
    def from_dict(d: dict[str, object]) -> "RingMemberEndpoint":
        return RingMemberEndpoint(
            member_id=str(d["member_id"]),
            numeric_rank=int(d["numeric_rank"]),
            data_host=str(d["data_host"]),
            data_port=int(d["data_port"]),
            role=str(d.get("role", "core")),
            joined_epoch=int(d.get("joined_epoch", 0)),
        )


@dataclass(frozen=True)
class RingRoutingSnapshot:
    """Local neighbor routing view derived from the consensus ring order."""

    membership_epoch: int
    local_member: RingMemberEndpoint
    prev_member: RingMemberEndpoint
    next_member: RingMemberEndpoint
    ring_order: tuple[RingMemberEndpoint, ...]
    ring_index: int

    @property
    def ring_size(self) -> int:
        return len(self.ring_order)


@dataclass
class _MemberRecord:
    endpoint: RingMemberEndpoint
    last_heartbeat: float


class RingConsensusService:
    """Lightweight consensus coordinator managing active ring membership.

    Runs two asynchronous CPU background threads:
    1. Non-blocking RPC server handling `join`, `leave`, `heartbeat`, and
       `query` requests over TCP;
    2. Failure detector evicting members whose heartbeats exceed
       `heartbeat_timeout_s` and advancing `membership_epoch`.
    """

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        port: int = 0,
        authkey: str = "",
        heartbeat_timeout_s: float = 2.0,
        sweep_interval_s: float = 0.05,
        on_membership_change: Callable[[int, tuple[RingMemberEndpoint, ...]], None] | None = None,
    ):
        if heartbeat_timeout_s <= 0:
            raise ValueError("heartbeat_timeout_s must be positive")
        self.host = host
        self.port = int(port)
        self.authkey = authkey
        self.heartbeat_timeout_s = float(heartbeat_timeout_s)
        self.sweep_interval_s = max(0.01, float(sweep_interval_s))
        self.on_membership_change = on_membership_change

        self._lock = threading.RLock()
        self._epoch = 0
        self._next_numeric_rank = 0
        # Ordered ring list preserving insertion positions (Appendix C.2 Reason 3).
        self._ring_ids: list[str] = []
        self._members: dict[str, _MemberRecord] = {}
        self._evicted: dict[str, int] = {}

        self._sock: socket.socket | None = None
        self._accept_thread: threading.Thread | None = None
        self._sweep_thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._client_threads: set[threading.Thread] = set()

    @property
    def endpoint(self) -> tuple[str, int]:
        if self._sock is None:
            raise RuntimeError("RingConsensusService is not started")
        bind_host, bind_port = self._sock.getsockname()
        pub_host = self.host if self.host not in {"0.0.0.0", ""} else bind_host
        return str(pub_host), int(bind_port)

    @property
    def membership_epoch(self) -> int:
        with self._lock:
            return self._epoch

    def active_ring(self) -> tuple[int, tuple[RingMemberEndpoint, ...]]:
        with self._lock:
            return self._epoch, tuple(self._members[mid].endpoint for mid in self._ring_ids)

    def evicted_members(self) -> dict[str, int]:
        with self._lock:
            return dict(self._evicted)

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
            name="libra-ring-consensus-rpc",
            daemon=True,
        )
        self._sweep_thread = threading.Thread(
            target=self._sweep_loop,
            name="libra-ring-consensus-heartbeat",
            daemon=True,
        )
        self._accept_thread.start()
        self._sweep_thread.start()
        return self.endpoint

    def close(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
        if self._accept_thread is not None:
            self._accept_thread.join(timeout=2.0)
        if self._sweep_thread is not None:
            self._sweep_thread.join(timeout=2.0)
        for th in list(self._client_threads):
            th.join(timeout=1.0)
        self._sock = None
        self._accept_thread = None
        self._sweep_thread = None

    def _notify_change_locked(self) -> None:
        if self.on_membership_change is not None:
            snapshot = tuple(self._members[mid].endpoint for mid in self._ring_ids)
            epoch = self._epoch
            try:
                self.on_membership_change(epoch, snapshot)
            except Exception:
                pass

    def register_member(
        self,
        *,
        member_id: str,
        data_host: str,
        data_port: int,
        role: str = "core",
        insert_after: str | None = None,
    ) -> tuple[int, tuple[RingMemberEndpoint, ...]]:
        now = time.monotonic()
        with self._lock:
            existing = self._members.get(member_id)
            if existing is not None and (
                existing.endpoint.data_host == data_host
                and existing.endpoint.data_port == int(data_port)
            ):
                existing.last_heartbeat = now
                return self._epoch, tuple(self._members[mid].endpoint for mid in self._ring_ids)

            self._epoch += 1
            if existing is not None:
                rank = existing.endpoint.numeric_rank
            else:
                rank = self._next_numeric_rank
                self._next_numeric_rank += 1

            ep = RingMemberEndpoint(
                member_id=member_id,
                numeric_rank=rank,
                data_host=data_host,
                data_port=int(data_port),
                role=role,
                joined_epoch=self._epoch,
            )
            self._members[member_id] = _MemberRecord(endpoint=ep, last_heartbeat=now)
            self._evicted.pop(member_id, None)
            if member_id not in self._ring_ids:
                if insert_after and insert_after in self._ring_ids:
                    pos = self._ring_ids.index(insert_after) + 1
                    self._ring_ids.insert(pos, member_id)
                else:
                    self._ring_ids.append(member_id)
            self._notify_change_locked()
            return self._epoch, tuple(self._members[mid].endpoint for mid in self._ring_ids)

    def remove_member(self, member_id: str) -> tuple[int, tuple[RingMemberEndpoint, ...]]:
        with self._lock:
            if member_id in self._members:
                self._members.pop(member_id, None)
                if member_id in self._ring_ids:
                    self._ring_ids.remove(member_id)
                self._epoch += 1
                self._notify_change_locked()
            return self._epoch, tuple(self._members[mid].endpoint for mid in self._ring_ids)

    def record_heartbeat(
        self, member_id: str
    ) -> tuple[bool, int, tuple[RingMemberEndpoint, ...]]:
        now = time.monotonic()
        with self._lock:
            rec = self._members.get(member_id)
            if rec is None:
                return False, self._epoch, tuple(self._members[mid].endpoint for mid in self._ring_ids)
            rec.last_heartbeat = now
            return True, self._epoch, tuple(self._members[mid].endpoint for mid in self._ring_ids)

    def _sweep_loop(self) -> None:
        while not self._stop.is_set():
            now = time.monotonic()
            with self._lock:
                expired = [
                    mid
                    for mid, rec in self._members.items()
                    if (now - rec.last_heartbeat) > self.heartbeat_timeout_s
                ]
                if expired:
                    self._epoch += 1
                    for mid in expired:
                        self._members.pop(mid, None)
                        if mid in self._ring_ids:
                            self._ring_ids.remove(mid)
                        self._evicted[mid] = self._epoch
                    self._notify_change_locked()
            self._stop.wait(self.sweep_interval_s)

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
                target=self._serve_client,
                args=(conn,),
                name="libra-ring-consensus-conn",
                daemon=True,
            )
            self._client_threads.add(th)
            th.start()

    def _serve_client(self, conn: socket.socket) -> None:
        try:
            with conn:
                conn.settimeout(5.0)
                while not self._stop.is_set():
                    try:
                        req = _recv_json_frame(conn)
                    except (ConnectionError, OSError, struct.error):
                        break
                    if self.authkey and req.get("authkey", "") != self.authkey:
                        _send_json_frame(conn, {"ok": False, "error": "invalid_authkey"})
                        break
                    op = str(req.get("op", ""))
                    if op == "join":
                        epoch, ring = self.register_member(
                            member_id=str(req["member_id"]),
                            data_host=str(req["data_host"]),
                            data_port=int(req["data_port"]),
                            role=str(req.get("role", "core")),
                            insert_after=req.get("insert_after") and str(req["insert_after"]),
                        )
                        _send_json_frame(
                            conn,
                            {
                                "ok": True,
                                "epoch": epoch,
                                "members": [m.to_dict() for m in ring],
                            },
                        )
                    elif op == "heartbeat":
                        alive, epoch, ring = self.record_heartbeat(str(req["member_id"]))
                        _send_json_frame(
                            conn,
                            {
                                "ok": alive,
                                "error": "" if alive else "not_registered_or_evicted",
                                "epoch": epoch,
                                "members": [m.to_dict() for m in ring],
                            },
                        )
                    elif op == "leave":
                        epoch, ring = self.remove_member(str(req["member_id"]))
                        _send_json_frame(
                            conn,
                            {
                                "ok": True,
                                "epoch": epoch,
                                "members": [m.to_dict() for m in ring],
                            },
                        )
                    elif op == "query":
                        epoch, ring = self.active_ring()
                        _send_json_frame(
                            conn,
                            {
                                "ok": True,
                                "epoch": epoch,
                                "members": [m.to_dict() for m in ring],
                            },
                        )
                    else:
                        _send_json_frame(conn, {"ok": False, "error": f"unknown_op:{op}"})
        finally:
            self._client_threads.discard(threading.current_thread())


class ReplicaControlAgent:
    """Per-replica asynchronous CPU control-plane agent.

    Maintains heartbeats with `RingConsensusService`, tracks live neighbor
    routing changes in the background, aborts any in-flight 2-SM kernel if an
    active neighbor is evicted mid-step, and atomically refreshes the local
    `HostPinnedRingDescriptor` at gradient-exchange boundaries.
    """

    def __init__(
        self,
        *,
        member_id: str,
        consensus_host: str,
        consensus_port: int,
        data_host: str,
        data_port: int,
        role: str = "core",
        authkey: str = "",
        heartbeat_interval_s: float = 0.2,
        rpc_timeout_s: float = 2.0,
    ):
        self.member_id = member_id
        self.consensus_host = consensus_host
        self.consensus_port = int(consensus_port)
        self.data_host = data_host
        self.data_port = int(data_port)
        self.role = role
        self.authkey = authkey
        self.heartbeat_interval_s = max(0.02, float(heartbeat_interval_s))
        self.rpc_timeout_s = float(rpc_timeout_s)

        self._lock = threading.RLock()
        self._cond = threading.Condition(self._lock)
        self._routing: RingRoutingSnapshot | None = None
        self._inflight_descriptor: HostPinnedRingDescriptor | None = None
        self._inflight_neighbors: set[str] = set()
        self._sock: socket.socket | None = None
        self._sock_lock = threading.Lock()
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._joined = False

    def _rpc(self, payload: dict[str, object]) -> dict[str, object]:
        msg = {"authkey": self.authkey, **payload}
        with self._sock_lock:
            for attempt in range(2):
                try:
                    if self._sock is None:
                        sock = socket.create_connection(
                            (self.consensus_host, self.consensus_port),
                            timeout=self.rpc_timeout_s,
                        )
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                        sock.settimeout(self.rpc_timeout_s)
                        self._sock = sock
                    _send_json_frame(self._sock, msg)
                    return _recv_json_frame(self._sock)
                except OSError:
                    if self._sock is not None:
                        try:
                            self._sock.close()
                        except OSError:
                            pass
                        self._sock = None
                    if attempt == 1:
                        raise
        raise ConnectionError("control-plane RPC failed")

    def join(self, *, insert_after: str | None = None) -> RingRoutingSnapshot:
        self._stop.clear()
        resp = self._rpc(
            {
                "op": "join",
                "member_id": self.member_id,
                "data_host": self.data_host,
                "data_port": self.data_port,
                "role": self.role,
                "insert_after": insert_after,
            }
        )
        if not resp.get("ok"):
            raise RuntimeError(f"failed to join ring consensus: {resp}")
        snap = self._apply_consensus_view(int(resp["epoch"]), resp["members"])
        self._joined = True
        if self._thread is None:
            self._thread = threading.Thread(
                target=self._heartbeat_loop,
                name=f"libra-ctrl-agent-{self.member_id}",
                daemon=True,
            )
            self._thread.start()
        assert snap is not None
        return snap

    def leave(self) -> None:
        self._stop.set()
        if self._joined:
            try:
                self._rpc({"op": "leave", "member_id": self.member_id})
            except Exception:
                pass
            self._joined = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        with self._sock_lock:
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

    def sync_now(self) -> RingRoutingSnapshot:
        resp = self._rpc({"op": "query"})
        if not resp.get("ok"):
            raise RuntimeError(f"consensus query failed: {resp}")
        snap = self._apply_consensus_view(int(resp["epoch"]), resp["members"])
        if snap is None:
            raise RuntimeError(f"member {self.member_id} is no longer in the active ring")
        return snap

    def current_routing(self) -> RingRoutingSnapshot:
        with self._lock:
            if self._routing is None:
                raise RuntimeError(f"ReplicaControlAgent({self.member_id}) has not joined")
            return self._routing

    def wait_for_epoch(self, min_epoch: int, *, timeout_s: float = 2.0) -> RingRoutingSnapshot:
        deadline = time.monotonic() + timeout_s
        with self._cond:
            while (self._routing is None or self._routing.membership_epoch < min_epoch) and not self._stop.is_set():
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                self._cond.wait(timeout=min(rem, 0.05))
            if self._routing is not None and self._routing.membership_epoch >= min_epoch:
                return self._routing
        return self.sync_now()

    def refresh_pinned_descriptor(
        self,
        descriptor: HostPinnedRingDescriptor,
        *,
        sync: bool = False,
    ) -> RingRoutingSnapshot:
        """Atomically refresh the host-pinned descriptor at a launch boundary."""
        snap = self.sync_now() if sync else self.current_routing()
        descriptor.update_topology(
            ring_size=snap.ring_size,
            ring_index=snap.ring_index,
            prev_rank=snap.prev_member.numeric_rank,
            next_rank=snap.next_member.numeric_rank,
            membership_epoch=snap.membership_epoch,
        )
        return snap

    def bind_inflight_exchange(
        self,
        descriptor: HostPinnedRingDescriptor,
        routing: RingRoutingSnapshot,
    ) -> None:
        with self._lock:
            self._inflight_descriptor = descriptor
            if routing.ring_size > 1:
                self._inflight_neighbors = {
                    routing.prev_member.member_id,
                    routing.next_member.member_id,
                }
            else:
                self._inflight_neighbors = set()

    def clear_inflight_exchange(self, descriptor: HostPinnedRingDescriptor) -> None:
        with self._lock:
            if self._inflight_descriptor is descriptor:
                self._inflight_descriptor = None
                self._inflight_neighbors = set()

    def _apply_consensus_view(
        self,
        epoch: int,
        raw_members: object,
    ) -> RingRoutingSnapshot | None:
        assert isinstance(raw_members, list)
        ring = tuple(RingMemberEndpoint.from_dict(m) for m in raw_members)
        live_ids = {m.member_id for m in ring}
        idx = next((i for i, m in enumerate(ring) if m.member_id == self.member_id), -1)

        with self._cond:
            # If an in-flight kernel's predecessor or successor just vanished
            # from the consensus active set, abort the busy-polling kernel
            # immediately so it never stalls waiting for a dead peer.
            if (
                self._inflight_descriptor is not None
                and self._inflight_neighbors
                and not self._inflight_neighbors.issubset(live_ids)
            ):
                self._inflight_descriptor.abort()

            if idx < 0:
                self._routing = None
                self._cond.notify_all()
                return None

            n = len(ring)
            snap = RingRoutingSnapshot(
                membership_epoch=epoch,
                local_member=ring[idx],
                prev_member=ring[(idx - 1) % n],
                next_member=ring[(idx + 1) % n],
                ring_order=ring,
                ring_index=idx,
            )
            if self._routing is None or epoch >= self._routing.membership_epoch:
                self._routing = snap
            self._cond.notify_all()
            return self._routing

    def _heartbeat_loop(self) -> None:
        while not self._stop.is_set():
            try:
                resp = self._rpc({"op": "heartbeat", "member_id": self.member_id})
                if "epoch" in resp and "members" in resp:
                    self._apply_consensus_view(int(resp["epoch"]), resp["members"])
            except Exception:
                pass
            self._stop.wait(self.heartbeat_interval_s)
