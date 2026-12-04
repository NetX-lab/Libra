"""Unit and integration tests for PD-disaggregated C-MLFQ scheduler and KV transfer."""

from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path
import sys
import types
import unittest


def _bootstrap_rl_framework() -> None:
    if importlib.util.find_spec("RL_Framework") is None:
        repo_root = Path(__file__).resolve().parents[1]
        spec = importlib.util.spec_from_file_location(
            "RL_Framework",
            repo_root / "__init__.py",
            submodule_search_locations=[str(repo_root)],
        )
        if spec is not None and spec.loader is not None:
            module = importlib.util.module_from_spec(spec)
            sys.modules["RL_Framework"] = module
            spec.loader.exec_module(module)

    if "httpx" not in sys.modules and importlib.util.find_spec("httpx") is None:
        httpx_stub = types.ModuleType("httpx")
        httpx_stub.ReadError = type("ReadError", (Exception,), {})
        httpx_stub.RemoteProtocolError = type("RemoteProtocolError", (Exception,), {})
        httpx_stub.AsyncClient = object
        httpx_stub.Timeout = object
        httpx_stub.Limits = object
        sys.modules["httpx"] = httpx_stub

    if "torch" not in sys.modules and importlib.util.find_spec("torch") is None:
        torch_stub = types.ModuleType("torch")
        torch_stub.Tensor = object
        sys.modules["torch"] = torch_stub

    if "numpy" not in sys.modules and importlib.util.find_spec("numpy") is None:
        numpy_stub = types.ModuleType("numpy")

        def _percentile(values, q):
            vals = sorted(float(v) for v in values)
            if not vals:
                return 0.0
            k = (len(vals) - 1) * (float(q) / 100.0)
            lo = int(k)
            hi = min(lo + 1, len(vals) - 1)
            return vals[lo] + (vals[hi] - vals[lo]) * (k - lo)

        numpy_stub.percentile = _percentile
        sys.modules["numpy"] = numpy_stub


_bootstrap_rl_framework()

from RL_Framework.config import (
    HeterogeneousInstanceConfig,
    HeterogeneousRolloutConfig,
    SchedulingConfig,
)
from RL_Framework.engine.heterogeneous_engine import HeterogeneousRolloutEngine
from RL_Framework.engine.rollout_engine import MockRolloutEngine, VLLMRolloutEngine
from RL_Framework.infra.scheduling.cmlfq_prefix_tree import CausalPrefixTree, Trajectory
from RL_Framework.infra.scheduling.cmlfq_tool_state import (
    ExecutionStatus,
    PayloadSizeClass,
    ToolReturnState,
)
from RL_Framework.infra.scheduling.factory import SchedulerFactory
from RL_Framework.infra.scheduling.pd_cmlfq_scheduler import PDCMLFQScheduler


class _SpyRolloutEngine(MockRolloutEngine):
    """Spy engine recording prefill_only / decode_with_kv / generate payloads."""

    def __init__(self, instance_id: str, *, return_kv_params: dict | None = None):
        super().__init__(text=f"output_from_{instance_id}")
        self.instance_id = instance_id
        self.return_kv_params = return_kv_params or {
            "remote_engine_id": instance_id,
            "remote_block_ids": [10, 11],
        }
        self.prefill_calls: list[dict] = []
        self.decode_calls: list[dict] = []
        self.generate_calls: list[dict] = []
        self.on_prefill_complete = None

    async def prefill_only(
        self,
        prompt: str,
        *,
        kv_transfer_backend: str = "vllm_kv_transfer",
        remote_host: str = "",
        remote_port: int = 0,
        bootstrap_room: int | None = None,
        **kwargs,
    ):
        self.prefill_calls.append({
            "prompt": prompt,
            "kv_transfer_backend": kv_transfer_backend,
            "remote_host": remote_host,
            "remote_port": remote_port,
            "bootstrap_room": bootstrap_room,
            **kwargs,
        })
        if callable(self.on_prefill_complete):
            self.on_prefill_complete()
        res = await super().prefill_only(
            prompt,
            kv_transfer_backend=kv_transfer_backend,
            remote_host=remote_host,
            remote_port=remote_port,
            bootstrap_room=bootstrap_room,
            **kwargs,
        )
        if kv_transfer_backend == "vllm_kv_transfer":
            res["kv_transfer_params"] = dict(self.return_kv_params)
        return res

    async def decode_with_kv(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 1024,
        kv_transfer_backend: str = "vllm_kv_transfer",
        prefill_kv_params: dict | None = None,
        bootstrap_host: str = "",
        bootstrap_port: int = 0,
        bootstrap_room: int | None = None,
        **kwargs,
    ):
        self.decode_calls.append({
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            "kv_transfer_backend": kv_transfer_backend,
            "prefill_kv_params": prefill_kv_params,
            "bootstrap_host": bootstrap_host,
            "bootstrap_port": bootstrap_port,
            "bootstrap_room": bootstrap_room,
            **kwargs,
        })
        return {
            "text": self.text,
            "tokens": [1, 2, 3],
            "logprobs": [-0.1, -0.2, -0.3],
            "finish_reason": "stop",
        }

    async def generate(self, prompt: str, max_new_tokens: int = 1024, **kwargs):
        self.generate_calls.append({
            "prompt": prompt,
            "max_new_tokens": max_new_tokens,
            **kwargs,
        })
        return {
            "text": self.text,
            "tokens": [1, 2],
            "logprobs": [-0.1, -0.2],
            "finish_reason": "stop",
        }


class TestPDCMLFQScheduler(unittest.TestCase):
    def _make_pd_scheduler(self, *, prefix_tree=None, max_queue_length=10) -> PDCMLFQScheduler:
        scheduler = PDCMLFQScheduler(
            prefix_tree=prefix_tree,
            max_queue_length=max_queue_length,
            decode_growth_budget_tokens=2048,
            decode_long_tail_threshold_tokens=4096,
        )
        scheduler.register_instance(0, "p0", tp_degree=2, role="prefill", host="10.0.0.1", kv_port=15000)
        scheduler.register_instance(1, "p1", tp_degree=2, role="prefill", host="10.0.0.2", kv_port=15001)
        scheduler.register_instance(2, "d0", tp_degree=4, role="decode", host="10.0.0.3", kv_port=15002)
        scheduler.register_instance(3, "d1", tp_degree=4, role="decode", host="10.0.0.4", kv_port=15003)
        return scheduler

    def test_prefill_prefix_cache_affinity_and_overload_avoidance(self):
        scheduler = self._make_pd_scheduler(max_queue_length=2)
        # First schedule of prompt_a picks p0 (tie-broken by index 0), then release_prefill caches it.
        r1 = scheduler.schedule(input_tokens=8000, prompt_id="prompt_a", max_new_tokens=512)
        self.assertEqual(r1.prefill_instance_index, 0)
        scheduler.release_prefill(r1.request_id)
        scheduler.finish_request(r1.request_id, 200)

        # Give p1 some background load and ensure prompt_a sticks to p0 via prefix cache.
        p1 = scheduler.get_instance_handle(1)
        p1.inc_active(prompt_tokens=1000, expected_output_tokens=1)
        r2 = scheduler.schedule(input_tokens=8000, prompt_id="prompt_a", max_new_tokens=512)
        self.assertEqual(r2.prefill_instance_index, 0)
        scheduler.finish_request(r2.request_id, 200)

        # Now overload p0 up to max_queue_length; prompt_a must avoid p0 and route to p1.
        p0 = scheduler.get_instance_handle(0)
        p0.inc_active(prompt_tokens=1000, expected_output_tokens=1)
        p0.inc_active(prompt_tokens=1000, expected_output_tokens=1)
        r3 = scheduler.schedule(input_tokens=8000, prompt_id="prompt_a", max_new_tokens=512)
        self.assertEqual(r3.prefill_instance_index, 1)
        scheduler.finish_request(r3.request_id, 200)

    def test_decode_residual_prediction_long_tail_stagger_and_global_nc(self):
        tree = CausalPrefixTree()
        state = ToolReturnState(
            tool_type="bash",
            execution_status=ExecutionStatus.ToolSuccess,
            payload_size_class=PayloadSizeClass.SizeSmall,
        )
        for _ in range(3):
            tree.insert(
                Trajectory(
                    prompt_id="long_prompt",
                    return_states=[state],
                    total_remaining_lengths=[6000.0],
                    total_length=6000.0,
                )
            )
            tree.insert(
                Trajectory(
                    prompt_id="short_prompt",
                    return_states=[state],
                    total_remaining_lengths=[500.0],
                    total_length=500.0,
                )
            )

        scheduler = self._make_pd_scheduler(prefix_tree=tree)
        # First long-tail request lands on d0 (index 2).
        r_long_1 = scheduler.schedule(input_tokens=2000, prompt_id="long_prompt", max_new_tokens=8192)
        self.assertEqual(r_long_1.category, "long")
        self.assertEqual(r_long_1.decode_instance_index, 2)

        # Second long-tail request staggers to d1 (index 3) even if d0 had fewer short requests.
        r_long_2 = scheduler.schedule(input_tokens=2000, prompt_id="long_prompt", max_new_tokens=8192)
        self.assertEqual(r_long_2.category, "long")
        self.assertEqual(r_long_2.decode_instance_index, 3)

        # Short requests follow Global NC (active_requests N, active_tokens C).
        d0 = scheduler.get_instance_handle(2)
        d1 = scheduler.get_instance_handle(3)
        # Equal active_requests (1 each); artificially give d0 smaller active_tokens.
        d1.inc_active(prompt_tokens=10000, expected_output_tokens=100)
        r_short = scheduler.schedule(input_tokens=500, prompt_id="short_prompt", max_new_tokens=1024)
        self.assertEqual(r_short.category, "short")
        self.assertEqual(r_short.decode_instance_index, d0.index)

        scheduler.finish_request(r_long_1.request_id, 6000)
        scheduler.finish_request(r_long_2.request_id, 6000)
        scheduler.finish_request(r_short.request_id, 500)
        self.assertEqual(d0.active_requests, 0)
        self.assertEqual(d1.active_requests, 1)  # only the manually added test load remains

    def test_decode_kv_capacity_soft_filter(self):
        scheduler = self._make_pd_scheduler()
        d0 = scheduler.get_instance_handle(2)
        d1 = scheduler.get_instance_handle(3)
        d0.kv_capacity_tokens = 10000
        d1.kv_capacity_tokens = 50000
        # Put d0 close to capacity so input_tokens(4000) + growth_budget(2048) exceeds 10000.
        d0.inc_active(prompt_tokens=5000, expected_output_tokens=0)
        res = scheduler.schedule(input_tokens=4000, prompt_id="cap_test", max_new_tokens=1024)
        self.assertEqual(res.decode_instance_index, 3)
        scheduler.finish_request(res.request_id, 100)

    def test_factory_creates_pd_cmlfq(self):
        hetero_cfg = HeterogeneousRolloutConfig(
            enabled=True,
            instances=[
                HeterogeneousInstanceConfig(instance_id="p0", tp=2, role="prefill", host="10.0.0.1", port=8000, kv_port=15000),
                HeterogeneousInstanceConfig(instance_id="d0", tp=4, role="decode", host="10.0.0.2", port=8001, kv_port=15001),
            ],
            scheduling=SchedulingConfig(
                scheduler_type="pd_cmlfq",
                pd_disaggregation_enabled=True,
                pd_kv_transfer_backend="sglang_bootstrap",
                pd_decode_growth_budget_tokens=4096,
            ),
        )
        scheduler = SchedulerFactory.create("pd_cmlfq", hetero_cfg)
        self.assertIsInstance(scheduler, PDCMLFQScheduler)
        self.assertEqual(scheduler.kv_transfer_backend, "sglang_bootstrap")
        self.assertEqual(scheduler.decode_growth_budget_tokens, 4096)


class TestPDDisaggregatedEngine(unittest.TestCase):
    def _build_engine(self, kv_backend: str):
        cfg = HeterogeneousRolloutConfig(
            enabled=True,
            instances=[
                HeterogeneousInstanceConfig(instance_id="p0", tp=2, role="prefill", host="10.1.0.1", port=8100, kv_port=16100),
                HeterogeneousInstanceConfig(instance_id="d0", tp=4, role="decode", host="10.1.0.2", port=8200, kv_port=16200),
            ],
            scheduling=SchedulingConfig(
                scheduler_type="pd_cmlfq",
                pd_disaggregation_enabled=True,
                pd_kv_transfer_backend=kv_backend,
            ),
        )
        scheduler = SchedulerFactory.create("pd_cmlfq", cfg)
        engine = HeterogeneousRolloutEngine(model_path="test-model", scheduler=scheduler)
        engine.add_instance("p0", "10.1.0.1", 8100, tp_degree=2, role="prefill", kv_port=16100)
        engine.add_instance("d0", "10.1.0.2", 8200, tp_degree=4, role="decode", kv_port=16200)
        p_spy = _SpyRolloutEngine("p0", return_kv_params={"remote_engine_id": "p0_eng", "remote_block_ids": [7, 8]})
        d_spy = _SpyRolloutEngine("d0")
        engine.engines = [p_spy, d_spy]
        return engine, scheduler, p_spy, d_spy

    def test_vllm_kv_transfer_end_to_end_and_early_prefill_release(self):
        engine, scheduler, p_spy, d_spy = self._build_engine("vllm_kv_transfer")
        p_handle = scheduler.get_instance_handle(0)
        d_handle = scheduler.get_instance_handle(1)

        observed_during_decode = {}

        orig_decode = d_spy.decode_with_kv

        async def wrapped_decode(*args, **kwargs):
            observed_during_decode["p_active"] = p_handle.active_requests
            observed_during_decode["d_active"] = d_handle.active_requests
            return await orig_decode(*args, **kwargs)

        d_spy.decode_with_kv = wrapped_decode

        out = asyncio.run(
            engine.generate(
                prompt="solve x + 1 = 2",
                max_new_tokens=256,
                input_tokens=512,
                prompt_id="math_1",
            )
        )

        self.assertEqual(len(p_spy.prefill_calls), 1)
        self.assertEqual(len(d_spy.decode_calls), 1)
        self.assertEqual(p_spy.prefill_calls[0]["remote_host"], "10.1.0.2")
        self.assertEqual(p_spy.prefill_calls[0]["remote_port"], 16200)
        self.assertEqual(
            d_spy.decode_calls[0]["prefill_kv_params"],
            {"remote_engine_id": "p0_eng", "remote_block_ids": [7, 8]},
        )
        # P load must be released before D decode completes!
        self.assertEqual(observed_during_decode["p_active"], 0)
        self.assertEqual(observed_during_decode["d_active"], 1)

        # Both handles return to 0 after completion.
        self.assertEqual(p_handle.active_requests, 0)
        self.assertEqual(p_handle.active_tokens, 0)
        self.assertEqual(d_handle.active_requests, 0)
        self.assertEqual(d_handle.active_tokens, 0)
        self.assertEqual(out["_schedule_info"]["prefill_instance_index"], 0)
        self.assertEqual(out["_schedule_info"]["decode_instance_index"], 1)
        self.assertEqual(out["_schedule_info"]["kv_transfer_backend"], "vllm_kv_transfer")

    def test_sglang_bootstrap_end_to_end(self):
        engine, scheduler, p_spy, d_spy = self._build_engine("sglang_bootstrap")
        asyncio.run(
            engine.generate(
                prompt="write a patch",
                max_new_tokens=512,
                input_tokens=1024,
                prompt_id="swe_1",
            )
        )
        self.assertEqual(len(p_spy.prefill_calls), 1)
        self.assertEqual(len(d_spy.decode_calls), 1)
        p_call = p_spy.prefill_calls[0]
        d_call = d_spy.decode_calls[0]
        self.assertEqual(p_call["remote_host"], "10.1.0.1")
        self.assertEqual(p_call["remote_port"], 16100)
        self.assertEqual(d_call["bootstrap_host"], "10.1.0.1")
        self.assertEqual(d_call["bootstrap_port"], 16100)
        self.assertIsNotNone(p_call["bootstrap_room"])
        self.assertEqual(p_call["bootstrap_room"], d_call["bootstrap_room"])
        self.assertEqual(scheduler.get_instance_handle(0).active_requests, 0)
        self.assertEqual(scheduler.get_instance_handle(1).active_requests, 0)

    def test_vllm_rollout_engine_kv_payload_construction(self):
        captured_payloads = []

        class _FakeResponse:
            status_code = 200
            headers = {}

            def json(self):
                return {
                    "choices": [{"text": "ok", "logprobs": {"tokens": ["ok"], "token_logprobs": [-0.1]}}],
                    "kv_transfer_params": {"remote_engine_id": "vllm-p0", "remote_block_ids": [1, 2]},
                }

        class _FakeClient:
            is_closed = False

            async def post(self, url, json=None, **kwargs):
                del url, kwargs
                captured_payloads.append(json)
                return _FakeResponse()

        vllm_p = VLLMRolloutEngine(host="10.2.0.1", port=9000, model_path="m")
        vllm_p.http_client = _FakeClient()
        vllm_d = VLLMRolloutEngine(host="10.2.0.2", port=9001, model_path="m")
        vllm_d.http_client = _FakeClient()

        async def _run():
            loop = asyncio.get_running_loop()
            vllm_p._http_client_loop = loop
            vllm_d._http_client_loop = loop
            try:
                p_out = await vllm_p.prefill_only(
                    "hello",
                    kv_transfer_backend="vllm_kv_transfer",
                    remote_host="10.2.0.2",
                    remote_port=19001,
                )
                await vllm_d.decode_with_kv(
                    "hello",
                    max_new_tokens=128,
                    kv_transfer_backend="vllm_kv_transfer",
                    prefill_kv_params=p_out.get("kv_transfer_params"),
                )
                await vllm_p.prefill_only(
                    "hello",
                    kv_transfer_backend="sglang_bootstrap",
                    remote_host="10.2.0.1",
                    remote_port=29000,
                    bootstrap_room=42,
                )
                await vllm_d.decode_with_kv(
                    "hello",
                    max_new_tokens=64,
                    kv_transfer_backend="sglang_bootstrap",
                    bootstrap_host="10.2.0.1",
                    bootstrap_port=29000,
                    bootstrap_room=42,
                )
            finally:
                vllm_p.http_client = None
                vllm_d.http_client = None

        asyncio.run(_run())
        self.assertEqual(len(captured_payloads), 4)
        self.assertTrue(captured_payloads[0]["kv_transfer_params"]["do_remote_decode"])
        self.assertFalse(captured_payloads[0]["kv_transfer_params"]["do_remote_prefill"])
        self.assertEqual(captured_payloads[0]["max_tokens"], 1)
        self.assertTrue(captured_payloads[1]["kv_transfer_params"]["do_remote_prefill"])
        self.assertEqual(captured_payloads[1]["kv_transfer_params"]["remote_block_ids"], [1, 2])
        self.assertEqual(captured_payloads[2]["bootstrap_room"], 42)
        self.assertEqual(captured_payloads[3]["bootstrap_port"], 29000)


if __name__ == "__main__":
    unittest.main()
