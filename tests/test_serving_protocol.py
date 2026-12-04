"""Shared serving correctness across physical TP workers and request lifetimes."""

import asyncio
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace as NS
import sys

import pytest
import torch

from RL_Framework.scripts.serving_protocol import ServingState, GenerationMiddleware
from RL_Framework.vllm_hot_reload import InplaceReloadWorkerExtension


def workers(tp, generation=1, tensors=7, offset=0):
    return [dict(rank=rank, nccl_rank=1+offset+rank, service_generation=generation,
                 received_tensors=tensors, loaded_parameters=tensors, receive_complete=True) for rank in range(tp)]


@pytest.mark.parametrize('tp', [1, 2, 4])
def test_initial_and_all_tp_publication_identity(tp):
    async def run():
        state = ServingState(tp, '/models/test')
        assert state.status()['server_generation_verified']
        assert state.optimizer_revision == state.server_generation == 0
        await state.begin_reload(0)
        state.install(snapshot_id='revision100', optimizer_revision=100, workers=workers(tp, offset=4), rank_offset=4)
        await state.reopen()
        status = state.status()
        assert status['server_generation'] == 1 and status['optimizer_revision'] == 100
        assert status['workers'] == workers(tp, offset=4)
        assert status['server_generation_verified']
    asyncio.run(run())


@pytest.mark.parametrize('mutate', [
    lambda rows: rows.pop(),
    lambda rows: rows[1].update(rank=0),
    lambda rows: rows[1].update(service_generation=0),
    lambda rows: rows[1].update(receive_complete=False),
    lambda rows: rows[1].update(received_tensors=6),
    lambda rows: rows[1].update(nccl_rank=20),
])
def test_incomplete_stale_or_inconsistent_tp_receipts_cannot_advance(mutate):
    async def run():
        state = ServingState(2)
        await state.begin_reload(0)
        rows = workers(2)
        mutate(rows)
        with pytest.raises(RuntimeError):
            state.install(snapshot_id='new', optimizer_revision=1, workers=rows)
        await state.fail('invalid receipt')
        assert not state.status()['server_generation_verified']
        assert state.server_generation == 0
        with pytest.raises(RuntimeError):
            await state.reopen()
        with pytest.raises(RuntimeError):
            await state.enter()
    asyncio.run(run())


def test_reload_drains_inflight_requests_before_install():
    async def run():
        state = ServingState(2)
        assert await state.enter() == 0
        installing = asyncio.create_task(state.begin_reload(0))
        await asyncio.sleep(0)
        assert state.closed and not installing.done()
        waiting = asyncio.create_task(state.enter())
        await asyncio.sleep(0)
        assert not waiting.done()
        await state.leave()
        await installing
        state.install(snapshot_id='new', optimizer_revision=1, workers=workers(2))
        await state.reopen()
        assert await waiting == 1
        await state.leave()
        assert state.active_requests == 0
    asyncio.run(run())


def test_positive_drain_timeout_reopens_before_any_mutation():
    async def run():
        state = ServingState(1)
        await state.enter()
        with pytest.raises(asyncio.TimeoutError):
            await state.begin_reload(.001)
        assert not state.closed and state.failed is None and state.server_generation == 0
        await state.leave()
    asyncio.run(run())


def test_generation_headers_attest_completion_without_changing_request_body():
    async def run():
        state, sent = ServingState(1), []
        received_payload = []
        async def app(scope, receive, send):
            received_payload.append(json.loads((await receive())['body']))
            await send(dict(type='http.response.start', status=200, headers=[(b'content-type', b'application/json')]))
            await send(dict(type='http.response.body', body=b'{"choices":[]}'))
        middleware = GenerationMiddleware(app, state)
        payload = dict(prompt=[1, 2, 3], seed=42, temperature=.8, top_p=.95, custom_field='unchanged')
        async def receive():
            return dict(type='http.request', body=json.dumps(payload).encode(), more_body=False)
        async def send(message):
            sent.append(message)
        scope = dict(type='http', method='POST', path='/v1/completions',
                     headers=[(b'x-libra-request-id', b'actual-request')])
        await middleware(scope, receive, send)
        headers = dict(sent[0]['headers'])
        assert headers[b'x-libra-request-id'] == b'actual-request'
        assert headers[b'x-libra-service-generation'] == b'0'
        assert headers[b'x-libra-optimizer-revision'] == b'0'
        assert headers[b'x-libra-service-generation-verified'] == b'1'
        assert headers[b'x-libra-reload-overlap'] == b'0'
        assert state.active_requests == 0
        assert received_payload == [payload]
    asyncio.run(run())


@pytest.mark.parametrize('consume_all', [True, False])
def test_worker_attests_actual_source_tensor_count_and_done_marker(monkeypatch, consume_all):
    from RL_Framework.infra.sync import nccl_weight_sync
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)
    def source(spec):
        for i in range(3):
            yield f'weight{i}', torch.ones(1)
    monkeypatch.setattr(nccl_weight_sync, 'receive_weights', source)
    worker = InplaceReloadWorkerExtension()
    worker.rank = 1
    def load(weights):
        if consume_all:
            return {name for name, tensor in weights}
        return {next(weights)[0]}
    worker.model_runner = NS(model=NS(load_weights=load))
    if not consume_all:
        with pytest.raises(RuntimeError, match='done marker'):
            worker.reload_weights_nccl('host', 1, 3, 0)
        assert getattr(worker, '_libra_service_generation', 0) == 0
    else:
        result = worker.reload_weights_nccl('host', 1, 3, 0, expected_tensor_count=3)
        assert result['receive_complete'] and result['received_tensors'] == 3
        assert result['service_generation'] == 1 and result['nccl_rank'] == 2


def test_supervisor_echoes_snapshot_and_revision_into_physical_ack(tmp_path, monkeypatch):
    path = Path(__file__).resolve().parents[1] / 'scripts/restartable_vllm_server.py'
    spec = importlib.util.spec_from_file_location('serving_supervisor_test', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    request = dict(mode='nccl', version=100, snapshot_id='final', optimizer_revision=100,
        topology_epoch=8, nccl_host='train', nccl_port=29620, nccl_world_size=5,
        nccl_rank_offsets={'current': 0}, nccl_chunk_bytes=1024)
    args = NS(instance_id='current', control_dir=str(tmp_path), health_url='http://service/health',
        initial_model='/models/test', ready_timeout=0, reload_strategy='parallel', reload_method='inplace',
        poll_interval=.01, command=['server'])
    monkeypatch.setattr(module, 'parse_args', lambda: args)
    child = NS(poll=lambda: None)
    monkeypatch.setattr(module.subprocess, 'Popen', lambda *args, **kwargs: child)
    monkeypatch.setattr(module, 'wait_until_ready',
        lambda *args: module.write_json_atomic(tmp_path / 'reload_request.json', request))
    monkeypatch.setattr(module, 'stop_process', lambda *args: None)
    monkeypatch.setattr(module.signal, 'signal', lambda *args: None)
    forwarded = []
    def reload(url, payload, timeout):
        forwarded.append(payload)
        return dict(workers=workers(4), service_instance_id='actual', service_generation=1)
    monkeypatch.setattr(module, 'reload_nccl', reload)
    calls = 0
    def sleep(seconds):
        nonlocal calls
        calls += 1
        if calls == 1:
            request['snapshot_id'] = 'same-params-new-topology'
            request['topology_epoch'] = 9
            (tmp_path / 'reload_request.json').write_text(json.dumps(request))
        else:
            raise KeyboardInterrupt()
    monkeypatch.setattr(module.time, 'sleep', sleep)
    assert module.main() == 130
    assert [payload['snapshot_id'] for payload in forwarded] == ['final', 'same-params-new-topology']
    ack = json.loads((tmp_path / 'ack_current_100.json').read_text())
    assert ack['snapshot_id'] == 'same-params-new-topology' and ack['optimizer_revision'] == 100
    assert ack['topology_epoch'] == 9 and ack['server_response']['service_instance_id'] == 'actual'



def load_serving_app(monkeypatch, tp=4, invalid_ack=False, request_started=None, request_release=None,
                     sleep_events=None, invalid_sleep_ack=False):
    """Import the actual FastAPI routes with only the unavailable vLLM runtime stubbed."""
    import argparse
    import types
    from fastapi import FastAPI, Request
    from fastapi.responses import JSONResponse
    modules = {}
    for name in ('vllm', 'vllm.entrypoints', 'vllm.entrypoints.openai',
                 'vllm.entrypoints.openai.api_server', 'vllm.entrypoints.openai.cli_args',
                 'vllm.utils', 'vllm.v1', 'vllm.v1.engine', 'vllm.v1.engine.core'):
        modules[name] = types.ModuleType(name)
        monkeypatch.setitem(sys.modules, name, modules[name])
    modules['vllm'].__version__ = '0.9.2'
    modules['vllm.entrypoints.openai'].api_server = modules['vllm.entrypoints.openai.api_server']
    modules['vllm.entrypoints.openai.cli_args'].make_arg_parser = lambda parser: parser
    modules['vllm.entrypoints.openai.cli_args'].validate_parsed_serve_args = lambda args: None
    modules['vllm.utils'].FlexibleArgumentParser = argparse.ArgumentParser
    modules['vllm.v1.engine.core'].EngineCore = type('Core', (), {})
    monkeypatch.setitem(sys.modules, 'uvloop', NS(run=lambda coroutine: None))
    def build(args):
        app = FastAPI()
        @app.post('/v1/completions')
        async def completion(request: Request):
            if request_started is not None:
                request_started.set()
                await request_release.wait()
            return JSONResponse(dict(choices=[dict(text='ok')], received=await request.json()))
        return app
    async def utility(name):
        assert name == 'libra_reset_prefix_cache'
        return True
    async def rpc(name, timeout, args=()):
        assert timeout is None or timeout == 120
        if name == 'reload_weights_nccl':
            rows = workers(tp, offset=args[3])
            return rows[:-1] if invalid_ack else rows
        if name == 'confirm_loan_phase':
            return [dict(rank=i) for i in range(tp - int(invalid_sleep_ack))]
        raise AssertionError(name)
    client = NS(collective_rpc=rpc, engine_core=NS(call_utility_async=utility))
    if sleep_events is not None:
        async def sleep(level):
            sleep_events.append(level)
        async def is_sleeping():
            return bool(sleep_events) and sleep_events[-1] == 2
        async def wake_up(tags=None):
            assert tags is None
            sleep_events.append('wake')
        client.sleep, client.is_sleeping, client.wake_up = sleep, is_sleeping, wake_up
    api = modules['vllm.entrypoints.openai.api_server']
    api.build_app = build
    api.engine_client = lambda request: request.app.state.client
    path = Path(__file__).resolve().parents[1] / 'scripts/vllm_hot_reload_api_server.py'
    spec = importlib.util.spec_from_file_location('libra_serving_routes_test', path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    app = module.build_app_with_reload_routes(NS(tensor_parallel_size=tp, model='/models/test',
                                                  enable_sleep_mode=sleep_events is not None))
    app.state.client = client
    return app


@pytest.mark.parametrize('invalid_sleep_ack', [False, True])
def test_level2_sleep_waits_for_real_requests_and_requires_all_lanes(monkeypatch, invalid_sleep_ack):
    import httpx

    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        sleep_events = []
        app = load_serving_app(monkeypatch, tp=2, request_started=started, request_release=release,
                               sleep_events=sleep_events, invalid_sleep_ack=invalid_sleep_ack)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url='http://service') as client:
            status = (await client.get('/publication/status')).json()
            request = asyncio.create_task(client.post('/v1/completions', json={}))
            await started.wait()
            body = dict(owner='return-transaction', server_instance_id=status['server_instance_id'],
                        server_generation=0, timeout_seconds=120)
            sleep = asyncio.create_task(client.post('/libra/loan/sleep', json=body))
            await asyncio.sleep(0)
            assert sleep_events == []
            release.set()
            assert (await request).status_code == 200
            result = await sleep
            assert sleep_events == [2]
            current = (await client.get('/publication/status')).json()
            assert current['closed'] and not current['server_generation_verified']
            if invalid_sleep_ack:
                assert result.status_code == 500
                assert current['failed']
            else:
                assert result.status_code == 200
                assert sorted(row['rank'] for row in result.json()['loan_workers']) == [0, 1]
                assert current['loan_phase'] == 'sleeping'
                assert current['server_instance_id'] == status['server_instance_id']
                assert (await client.post('/v1/completions', json={})).status_code == 409

    asyncio.run(run())


@pytest.mark.parametrize('staged', [False, True])
def test_woken_service_only_accepts_its_return_owner(monkeypatch, staged):
    import httpx

    async def run():
        sleep_events = []
        app = load_serving_app(monkeypatch, tp=2, sleep_events=sleep_events)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
                                     base_url='http://service') as client:
            status = (await client.get('/publication/status')).json()
            body = dict(owner='current-return', server_instance_id=status['server_instance_id'],
                        server_generation=0, timeout_seconds=120)
            assert (await client.post('/libra/loan/sleep', json=body)).status_code == 200
            assert (await client.post('/libra/loan/wake', json=dict(body, owner='stale'))).status_code == 409
            assert (await client.post('/libra/loan/wake', json=body)).status_code == 200
            assert sleep_events == [2, 'wake']
            assert (await client.post('/v1/completions', json={})).status_code == 409
            reload = dict(host='training', port=29620, world_size=3, rank_offset=0,
                          snapshot_id='new-snapshot', optimizer_revision=1, expected_tensor_count=7,
                          session_id='session', expected_service_instance_id=status['server_instance_id'],
                          timeout_seconds=120)
            assert (await client.post('/reload_weights_nccl', json=reload)).status_code == 409
            auth = dict(return_owner=body['owner'], expected_service_generation=0)
            assert (await client.post('/reload_weights_nccl', json=dict(reload, **dict(auth, expected_service_generation=1)))).status_code == 409
            if staged:
                drain = dict(snapshot_id=reload['snapshot_id'], server_instance_id=body['server_instance_id'],
                             server_generation=0, timeout_seconds=120, return_owner=body['owner'])
                assert (await client.post('/publication/drain', json=drain)).status_code == 200
                assert (await client.post('/reload_weights_nccl', json=dict(reload, **auth))).status_code == 409
                reload['staged'] = True
                stale_owner = dict(auth, return_owner='previous-loan')
                assert (await client.post('/reload_weights_nccl', json=dict(reload, **stale_owner))).status_code == 409
            result = await client.post('/reload_weights_nccl', json=dict(reload, **auth))
            assert result.status_code == 200
            assert result.json()['return_owner'] == body['owner']
            generated = await client.post('/v1/completions', json={})
            assert generated.status_code == 200
            assert generated.headers['x-libra-optimizer-revision'] == '1'
            assert generated.headers['x-libra-service-instance'] == body['server_instance_id']

    asyncio.run(run())


def test_real_http_routes_drain_requests_and_attest_physical_workers(monkeypatch):
    import httpx
    async def run():
        started, release = asyncio.Event(), asyncio.Event()
        app = load_serving_app(monkeypatch, request_started=started, request_release=release)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://service') as client:
            initial = (await client.get('/publication/status')).json()
            assert initial['server_generation_verified'] and initial['tp_size'] == 4
            generating = asyncio.create_task(client.post('/v1/completions',
                headers={'X-Libra-Request-Id': 'old-request'}, json=dict(prompt=[1])))
            await started.wait()
            publishing = asyncio.create_task(client.post('/reload_weights_nccl', json=dict(
                host='training', port=29620, world_size=5, rank_offset=0,
                snapshot_id='final100', optimizer_revision=100, timeout_seconds=0)))
            await asyncio.sleep(0)
            assert not publishing.done()
            waiting = asyncio.create_task(client.post('/v1/completions',
                headers={'X-Libra-Request-Id': 'new-request'}, json=dict(prompt=[1, 2], seed=42)))
            await asyncio.sleep(0)
            assert not waiting.done()
            release.set()
            old = await generating
            assert old.headers['x-libra-service-generation'] == '0'
            reply = await publishing
            assert reply.status_code == 200
            assert reply.json()['prefix_cache_cleared']
            assert len(reply.json()['workers']) == 4
            live = (await client.get('/publication/status')).json()
            assert live['optimizer_revision'] == 100 and live['snapshot_id'] == 'final100'
            assert live['server_generation'] == 1 and live['server_generation_verified']
            assert live['workers'] == reply.json()['workers']
            response = await waiting
            assert response.headers['x-libra-service-generation-verified'] == '1'
            assert response.headers['x-libra-service-generation'] == '1'
            assert response.json()['received'] == dict(prompt=[1, 2], seed=42)
    asyncio.run(run())


def test_real_http_partial_tp_failure_quarantines_service(monkeypatch):
    import httpx
    app = load_serving_app(monkeypatch, invalid_ack=True)
    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app, raise_app_exceptions=False), base_url='http://service') as client:
            response = await client.post('/reload_weights_nccl', json=dict(host='training', port=29620,
                world_size=5, rank_offset=0, snapshot_id='broken', optimizer_revision=1, timeout_seconds=0))
            assert response.status_code == 500
            state = (await client.get('/publication/status')).json()
            assert state['failed'] and not state['server_generation_verified']
            assert state['server_generation'] == 0
            assert (await client.post('/v1/completions', json=dict(prompt=[1]))).status_code == 409
    asyncio.run(run())


@pytest.mark.parametrize('session_id', ['', 'run-global-new-members'])
@pytest.mark.parametrize('tensor_count', [None, 3])
@pytest.mark.parametrize('staged', [False, True])
def test_nccl_session_wire_from_request_file_through_http_rpc_and_worker_spec(
        tmp_path, monkeypatch, session_id, tensor_count, staged):
    import httpx
    from RL_Framework.infra.sync import nccl_weight_sync
    from RL_Framework.infra.sync.publication_intent import decide_publication_intent
    app = load_serving_app(monkeypatch, tp=1)
    service_id = app.state.serving_state.server_instance_id
    specs, payloads, rpc_args = [], [], []
    worker = InplaceReloadWorkerExtension()
    worker.rank = 0
    worker.model_runner = NS(model=NS(load_weights=lambda source: {name for name, tensor in source}))
    monkeypatch.setattr(torch.cuda, 'current_device', lambda: 0)
    monkeypatch.setattr(torch.cuda, 'synchronize', lambda: None)

    def source(spec):
        specs.append(spec)
        yield from ((f'weight{i}', torch.ones(1)) for i in range(3))

    monkeypatch.setattr(nccl_weight_sync, 'receive_weights', source)

    async def rpc(name, timeout, args=()):
        assert name == 'reload_weights_nccl' and timeout is None
        rpc_args.append(args)
        return [worker.reload_weights_nccl(*args)]

    app.state.client.collective_rpc = rpc
    path = Path(__file__).resolve().parents[1] / 'scripts/restartable_vllm_server.py'
    spec = importlib.util.spec_from_file_location('session_wire_supervisor_test', path)
    supervisor = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(supervisor)
    request = dict(mode='nccl', version=2, snapshot_id='after-return', optimizer_revision=2,
        nccl_host='train', nccl_port=29620, nccl_world_size=2,
        nccl_rank_offsets={'returned': 0}, nccl_chunk_bytes=1024)
    if tensor_count is not None:
        request['expected_tensor_count'] = tensor_count
    if session_id:
        request.update(nccl_session_id=session_id, expected_service_instance_ids={
            'returned': app.state.serving_state.server_instance_id,
        })
    if staged:
        request.update(staged=True, optimizer_revision=None,
                       expected_service_instance_ids={'returned': service_id},
                       expected_service_generations={'returned': 0})
        write_json = supervisor.write_json_atomic

        def publish_intent_after_drain(path, data):
            write_json(path, data)
            if path.name == 'drained_returned_after-return.json':
                decide_publication_intent(tmp_path, request['snapshot_id'], optimizer_revision=2)

        monkeypatch.setattr(supervisor, 'write_json_atomic', publish_intent_after_drain)
    args = NS(instance_id='returned', control_dir=str(tmp_path), health_url='http://service/health',
        initial_model='/model', ready_timeout=0, reload_strategy='parallel', reload_method='inplace',
        poll_interval=.01, command=['server'])
    monkeypatch.setattr(supervisor, 'parse_args', lambda: args)
    monkeypatch.setattr(supervisor.subprocess, 'Popen', lambda *args, **kwargs: NS(poll=lambda: None))
    monkeypatch.setattr(supervisor, 'wait_until_ready', lambda *args:
        supervisor.write_json_atomic(tmp_path / 'reload_request.json', request))
    monkeypatch.setattr(supervisor, 'stop_process', lambda *args: None)
    monkeypatch.setattr(supervisor.signal, 'signal', lambda *args: None)

    def urlopen(message, timeout):
        payload = json.loads(message.data)
        route = message.full_url.removeprefix('http://service')
        if route == '/reload_weights_nccl':
            payloads.append(payload)
        else:
            assert staged and route == '/publication/drain'

        async def post():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                    base_url='http://service') as client:
                response = await client.post(route, json=payload)
                assert response.status_code == 200, response.text
                return response.content

        body = asyncio.run(post())
        class Response:
            status = 200
            def __enter__(self):
                return self
            def __exit__(self, *args):
                return False
            def read(self):
                return body
        return Response()

    def stop(seconds):
        raise KeyboardInterrupt()

    monkeypatch.setattr(supervisor.urllib.request, 'urlopen', urlopen)
    monkeypatch.setattr(supervisor.time, 'sleep', stop)
    assert supervisor.main() == 130
    assert len(payloads) == len(rpc_args) == len(specs) == 1
    assert payloads[0]['optimizer_revision'] == 2
    if session_id:
        assert payloads[0]['session_id'] == session_id
        assert rpc_args[0][-2:] == (tensor_count, session_id)
    else:
        assert 'session_id' not in payloads[0]
        assert len(rpc_args[0]) == (6 if tensor_count is None else 7)
    assert specs[0].session_id == session_id
    assert specs[0].rank == 1 and specs[0].world_size == 2
    ack = json.loads((tmp_path / 'ack_returned_2.json').read_text())
    reply = ack['server_response']
    assert ack['optimizer_revision'] == reply['optimizer_revision'] == 2
    assert reply['service_instance_id'] == service_id
    assert reply['prefix_cache_cleared'] and reply['workers'][0]['receive_complete']
    state = app.state.serving_state.status()
    assert state['server_generation_verified'] and state['optimizer_revision'] == 2
    assert state['server_generation'] == 1 and not state['closed']


def test_reload_drains_inflight_requests_and_reserved_dispatch_before_install():
    async def run():
        state = ServingState(2)
        lease = await state.acquire_kv_lease()
        assert await state.enter() == 0
        installing = asyncio.create_task(state.begin_reload(0))
        await asyncio.sleep(0)
        assert state.closed and not installing.done()
        with pytest.raises(RuntimeError):
            await state.acquire_kv_lease()
        waiting = asyncio.create_task(state.enter())
        await asyncio.sleep(0)
        assert not waiting.done()
        assert await state.enter(lease['lease_id']) == 0  # A previously reserved request progresses.
        await state.leave()
        await state.leave()
        assert not installing.done()
        await state.release_kv_lease(lease['lease_id'])
        await installing
        state.install(snapshot_id='new', optimizer_revision=1, workers=workers(2))
        await state.reopen()
        assert await waiting == 1
        await state.leave()
        assert state.active_requests == 0
    asyncio.run(run())


@pytest.mark.parametrize('expected_service', [None, 'retired-service'])
def test_nccl_session_rejects_missing_or_stale_uuid_before_drain_and_rpc(monkeypatch, expected_service):
    import httpx
    app = load_serving_app(monkeypatch, tp=1)
    state = app.state.serving_state

    async def unexpected(*args, **kwargs):
        pytest.fail('Rejected service identity must not drain or enter a worker RPC')

    monkeypatch.setattr(state, 'begin_reload', unexpected)
    app.state.client.collective_rpc = unexpected

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://service') as client:
            response = await client.post('/reload_weights_nccl', json=dict(host='train', port=29620,
                world_size=2, rank_offset=0, session_id='new-members',
                expected_service_instance_id=expected_service))
            assert response.status_code == 409
        assert state.server_generation == 0 and state.failed is None and not state.closed

    asyncio.run(run())


def test_http_capture_is_opt_in_and_prepares_each_tp_worker_once(monkeypatch):
    import httpx
    from RL_Framework.scripts import behavior_sampling

    monkeypatch.setenv('LIBRA_CAPTURE_BEHAVIOR', '1')
    app = load_serving_app(monkeypatch, tp=2)
    installs = []

    async def rpc(name, timeout):
        assert name == 'dependency_enable_behavior_capture' and timeout == 120
        installs.append('workers')
        return [dict(tp_rank=rank, installed=True) for rank in range(2)]

    app.state.client.collective_rpc = rpc
    monkeypatch.setattr(behavior_sampling, 'install_behavior_response',
                        lambda: installs.append('api'))

    async def run():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url='http://service') as client:
            prompt = {'prompt': [1, 2]}
            ordinary = await client.post('/v1/completions', json=prompt)
            assert ordinary.status_code == 200
            assert not installs
            for _ in range(2):
                captured = await client.post('/v1/completions', json=prompt,
                    headers={'X-Libra-Capture-Behavior': '1'})
                assert captured.status_code == 200
                assert captured.headers['x-libra-optimizer-revision'] == '0'
            assert installs == ['workers', 'api']
            assert app.state.serving_state.active_requests == 0

    asyncio.run(run())
