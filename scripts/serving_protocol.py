"""Keep request lifetimes and weight installation on one serving boundary."""
from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid


class ServingState:
    def __init__(self, tp_size, model_path='', *, sleep_enabled=False):
        if int(tp_size) < 1:
            raise ValueError('Expected positive physical TP worker count')
        self.tp_size = int(tp_size)
        self.server_instance_id = uuid.uuid4().hex
        self.server_generation = 0
        self.snapshot_id = 'initial:' + hashlib.sha256(str(model_path).encode()).hexdigest()
        self.optimizer_revision = 0
        self.workers = []
        self.active_requests = 0
        self.kv_leases = set()
        self.closed = False
        self.failed = None
        self.sleep_enabled = sleep_enabled
        self.loan_owner = None
        self.loan_phase = None
        self.loan_workers = []
        self.staged_reload = None
        self.condition = asyncio.Condition()

    def status(self):
        return dict(server_instance_id=self.server_instance_id, server_generation=self.server_generation,
            snapshot_id=self.snapshot_id, optimizer_revision=self.optimizer_revision,
            tp_size=self.tp_size, workers=self.workers, active_requests=self.active_requests,
            kv_leases=len(self.kv_leases), closed=self.closed, failed=self.failed,
            sleep_enabled=self.sleep_enabled, loan_phase=self.loan_phase,
            loan_owner_digest=hashlib.sha256(self.loan_owner.encode()).hexdigest() if self.loan_owner else None,
            loan_workers=self.loan_workers,
            server_generation_verified=self.failed is None and not self.closed,
            server_monotonic=time.monotonic())

    async def acquire_kv_lease(self, lease_id=None):
        async with self.condition:
            if self.closed or self.failed:
                raise RuntimeError('Rollout service is unavailable for a new KV lease')
            lease_id = lease_id or uuid.uuid4().hex
            self.kv_leases.add(lease_id)
            return dict(self.status(), lease_id=lease_id)

    async def release_kv_lease(self, lease_id):
        async with self.condition:
            self.kv_leases.discard(lease_id)
            self.condition.notify_all()

    async def enter(self, lease_id=None):
        async with self.condition:
            if lease_id is not None and lease_id not in self.kv_leases:
                raise RuntimeError('Unknown or expired KV lease')
            await self.condition.wait_for(lambda: not self.closed or lease_id in self.kv_leases
                                          or self.failed or self.loan_owner)
            if self.failed:
                raise RuntimeError('Rollout service is quarantined: ' + self.failed)
            if self.loan_owner and lease_id not in self.kv_leases:
                raise RuntimeError('Rollout service is lent')
            self.active_requests += 1
            return self.server_generation

    async def leave(self):
        async with self.condition:
            self.active_requests -= 1
            if self.active_requests < 0:
                raise RuntimeError('Unbalanced serving request lifetime')
            self.condition.notify_all()

    async def begin_reload(self, timeout, *, loan_owner=None):
        async with self.condition:
            if self.closed or self.failed:
                raise RuntimeError('Rollout service is unavailable for reload')
            self.closed = True
            self.loan_owner = loan_owner
            self.condition.notify_all()
            wait = self.condition.wait_for(lambda: self.active_requests == 0 and not self.kv_leases)
            try:
                if timeout > 0:
                    await asyncio.wait_for(wait, timeout)
                else:
                    await wait
            except BaseException:
                # No mutation occurred before the drain; retry is safe.
                self.closed = False
                self.loan_owner = None
                self.condition.notify_all()
                raise

    def require_loan_identity(self, owner, server_instance_id, server_generation):
        if (not self.sleep_enabled or not owner or self.failed
                or server_instance_id != self.server_instance_id or server_generation != self.server_generation
                or self.loan_owner is not None and owner != self.loan_owner):
            raise RuntimeError('Rollout loan owner or physical generation does not match')

    def confirm_loan_phase(self, phase, workers):
        if sorted(worker['rank'] for worker in workers) != list(range(self.tp_size)):
            raise RuntimeError('All TP workers must confirm the vLLM loan phase')
        self.loan_phase = phase
        self.loan_workers = workers

    def require_loan_phase(self, owner, server_instance_id, server_generation, phases):
        self.require_loan_identity(owner, server_instance_id, server_generation)
        if self.loan_owner != owner or self.loan_phase not in phases or not self.closed:
            raise RuntimeError('A verified loan phase is required before continuing the return')

    async def stage_reload(self, snapshot, identity, generation, timeout, *, return_owner=None):
        if (not snapshot or identity != self.server_instance_id
                or generation != self.server_generation or self.staged_reload is not None):
            raise RuntimeError('Publication drain targets a different service or transaction')
        if return_owner is not None:
            self.require_loan_phase(return_owner, identity, generation, ('woken',))
        else:
            await self.begin_reload(timeout)
        self.staged_reload = snapshot
        return dict(snapshot_id=snapshot, server_instance_id=identity, server_generation=generation)

    async def cancel_staged_reload(self, snapshot):
        if self.staged_reload != snapshot:
            return
        self.staged_reload = None
        if self.loan_owner is None:
            await self.reopen()

    def install(self, *, snapshot_id, optimizer_revision, workers, rank_offset=0, expected_tensor_count=None):
        if not self.closed:
            raise RuntimeError('Reload has no exclusive drained service ownership')
        ranks = [worker.get('rank') for worker in workers]
        if (len(workers) != self.tp_size or sorted(ranks) != list(range(self.tp_size))
                or any(worker.get('service_generation') != self.server_generation + 1 for worker in workers)):
            raise RuntimeError('All TP workers must attest the next service generation')
        if snapshot_id is not None:
            counts = {worker.get('received_tensors') for worker in workers}
            count = expected_tensor_count
            if count is None and len(counts) == 1:
                count = next(iter(counts))
            if (not snapshot_id or type(optimizer_revision) is not int or optimizer_revision < self.optimizer_revision
                    or type(count) is not int or count < 1
                    or sorted(worker.get('nccl_rank', -1) for worker in workers) != list(range(1+rank_offset, 1+rank_offset+self.tp_size))
                    or any(worker.get('receive_complete') is not True or worker.get('received_tensors') != count
                           or worker.get('loaded_parameters', 0) < 1 for worker in workers)):
                raise RuntimeError('Missing complete immutable-snapshot tensor receipt on a TP worker')
        self.server_generation += 1
        self.snapshot_id, self.optimizer_revision = snapshot_id, optimizer_revision if snapshot_id else 0
        self.workers = [dict(worker) for worker in workers]

    async def reopen(self):
        async with self.condition:
            if self.failed:
                raise RuntimeError('A failed service cannot be reopened')
            self.loan_owner = self.loan_phase = None
            self.loan_workers = []
            self.staged_reload = None
            self.closed = False
            self.condition.notify_all()

    async def fail(self, error):
        async with self.condition:
            self.failed = str(error)
            self.closed = True
            self.condition.notify_all()


def generation_headers(state, request_id, generation, status, streaming=False):
    verified = bool(state.failed is None and generation == state.server_generation
                    and 200 <= status < 300 and not streaming)
    values = {
        'x-libra-request-id': request_id,
        'x-libra-optimizer-revision': str(state.optimizer_revision),
        'x-libra-service-instance': state.server_instance_id,
        'x-libra-service-generation': str(state.server_generation),
        'x-libra-service-generation-start': str(generation),
        'x-libra-service-generation-end': str(state.server_generation),
        'x-libra-service-generation-verified': '1' if verified else '0',
        'x-libra-reload-overlap': '0' if generation == state.server_generation else '1',
    }
    return [(key.encode(), value.encode()) for key, value in values.items()]


class GenerationMiddleware:
    """Admit request lifetimes through the same boundary used by weight reload."""
    def __init__(self, app, state, ensure_behavior=None):
        self.app, self.state, self.ensure_behavior = app, state, ensure_behavior

    async def __call__(self, scope, receive, send):
        if (scope['type'] != 'http' or scope.get('method') != 'POST'
                or scope.get('path') not in {'/v1/completions', '/v1/chat/completions'}):
            return await self.app(scope, receive, send)
        headers = dict(scope.get('headers', []))
        request_id = headers.get(b'x-libra-request-id', uuid.uuid4().hex.encode()).decode()
        lease = headers.get(b'x-libra-kv-lease')
        try:
            generation = await self.state.enter(lease.decode() if lease else None)
        except RuntimeError as exc:
            body = json.dumps(dict(detail=str(exc))).encode()
            await send(dict(type='http.response.start', status=409, headers=[(b'content-type', b'application/json')]))
            return await send(dict(type='http.response.body', body=body))
        start, bodies, streaming = None, [], False
        async def observe(message):
            nonlocal start, streaming
            if message['type'] == 'http.response.start':
                start = dict(message)
                streaming = b'text/event-stream' in dict(message.get('headers', [])).get(b'content-type', b'')
                if streaming:
                    start['headers'] = list(start.get('headers', [])) + generation_headers(
                        self.state, request_id, generation, start['status'], streaming=True)
                    await send(start)
                return
            if message['type'] != 'http.response.body' or streaming:
                return await send(message)
            bodies.append(message)
            if not message.get('more_body', False):
                start['headers'] = list(start.get('headers', [])) + generation_headers(
                    self.state, request_id, generation, start['status'])
                await send(start)
                for part in bodies:
                    await send(part)
        try:
            if self.ensure_behavior is not None:
                await self.ensure_behavior(scope)
            await self.app(scope, receive, observe)
        finally:
            await self.state.leave()
