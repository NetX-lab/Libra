"""Support code for Rollout engine."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import threading
import time
from typing import Any

import httpx

from RL_Framework.workflow.behavior import SamplingEvidenceError

logger = logging.getLogger(__name__)


class MockRolloutEngine:
    """Small rollout engine for dependency and training-loop smoke tests."""

    def __init__(
        self,
        model_path: str = "",
        text: str | None = None,
    ):
        self.model_path = model_path
        self.text = text or os.environ.get("MOCK_ROLLOUT_TEXT", " The answer is 0.")
        self.num_instances = 1
        self.instance_urls = ["mock://local"]
        self.tp_list = [1]

    def wait_for_ready(self, timeout: float = 0.0):
        del timeout
        logger.info("Mock rollout engine is ready")

    async def close(self):
        return None

    def close_sync(self):
        return None

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        n: int = 1,
        input_tokens: int = 0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del prompt, max_new_tokens, temperature, top_p, n, input_tokens, kwargs
        return {
            "text": self.text,
            "tokens": [],
            "logprobs": [],
            "finish_reason": "mock",
        }

    async def prefill_only(
        self,
        prompt: str,
        *,
        kv_transfer_backend: str = "vllm_kv_transfer",
        remote_host: str = "",
        remote_port: int = 0,
        bootstrap_room: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del prompt, kwargs
        res: dict[str, Any] = {
            "text": "",
            "tokens": [],
            "logprobs": [],
            "finish_reason": "prefill",
        }
        if kv_transfer_backend == "vllm_kv_transfer":
            res["kv_transfer_params"] = {
                "remote_engine_id": "mock_prefill",
                "remote_block_ids": [0],
                "remote_host": remote_host,
                "remote_port": int(remote_port),
            }
        elif kv_transfer_backend == "sglang_bootstrap":
            res["bootstrap_room"] = bootstrap_room
        return res

    async def decode_with_kv(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 1024,
        kv_transfer_backend: str = "vllm_kv_transfer",
        prefill_kv_params: dict[str, Any] | None = None,
        bootstrap_host: str = "",
        bootstrap_port: int = 0,
        bootstrap_room: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        del kv_transfer_backend, prefill_kv_params, bootstrap_host, bootstrap_port, bootstrap_room
        return await self.generate(prompt=prompt, max_new_tokens=max_new_tokens, **kwargs)


class VLLMRolloutEngine:
    """V l l m rollout engine implementation."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int = 8000,
        model_path: str = "",
    ):
        self.host = host
        self.port = port
        self.model_path = model_path

        # URL
        self.base_url = f"http://{self.host}:{self.port}"
        self.health_url = f"{self.base_url}/health"
        self.completions_url = f"{self.base_url}/v1/completions"


        self.http_client: httpx.AsyncClient | None = None
        self._http_client_loop: asyncio.AbstractEventLoop | None = None

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    def wait_for_ready(self, timeout: float = 300.0):
        """Wait for ready."""
        import requests

        start_time = time.time()
        check_count = 0
        logger.info(f"Waiting for the vLLM service: {self.health_url}")

        while time.time() - start_time < timeout:
            check_count += 1
            try:
                response = requests.get(self.health_url, timeout=5)
                if response.status_code == 200:
                    logger.info(
                        f"The vLLM service is ready ({check_count} checks, "
                        f"elapsed{time.time() - start_time:.0f}s)"
                    )
                    return
            except Exception:
                if check_count % 15 == 0:
                    elapsed = time.time() - start_time
                    logger.info(
                        f"Waiting for vLLM to start... "
                        f"(waited {elapsed:.0f}s, {check_count} checks)"
                    )
            time.sleep(2.0)

        raise TimeoutError(
            f"The vLLM service did not become ready (waited{timeout}s), address: {self.base_url}"
        )

    async def _ensure_client(self):
        """Ensure client."""
        current_loop = asyncio.get_running_loop()
        if (
            self.http_client is None
            or self.http_client.is_closed
            or self._http_client_loop is not current_loop
        ):
            self.http_client = httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=float(os.environ.get("VLLM_CONNECT_TIMEOUT", "30")),
                    read=float(os.environ.get("VLLM_READ_TIMEOUT", "600")),
                    write=float(os.environ.get("VLLM_WRITE_TIMEOUT", "30")),
                    pool=float(os.environ.get("VLLM_POOL_TIMEOUT", "30")),
                )
            )
            self._http_client_loop = current_loop

    async def close(self):
        """Close."""
        if self.http_client is not None and not self.http_client.is_closed:
            await self.http_client.aclose()
            self.http_client = None
            self._http_client_loop = None

    def close_sync(self):
        """Best-effort synchronous close used during runtime reconfiguration."""
        if self.http_client is None or self.http_client.is_closed:
            self.http_client = None
            self._http_client_loop = None
            return
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                loop.create_task(self.http_client.aclose())
            else:
                loop.run_until_complete(self.http_client.aclose())
        except RuntimeError:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(self.http_client.aclose())
            finally:
                loop.close()
        finally:
            self.http_client = None
            self._http_client_loop = None

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        n: int = 1,
        input_tokens: int = 0,
        seed: int | None = None,
        stop: str | list[str] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate."""
        from RL_Framework.workflow.behavior import ValidatedBehaviorTrace, validate_behavior_trace
        prompt_token_ids = kwargs.pop("prompt_token_ids", None)
        capture_behavior = bool(kwargs.pop("capture_behavior", False))
        if prompt_token_ids is not None and (
            not isinstance(prompt_token_ids, list) or not prompt_token_ids
            or any(type(token) is not int or token < 0 for token in prompt_token_ids)
        ):
            error = SamplingEvidenceError if capture_behavior else ValueError
            raise error("Explicit prompt IDs must be nonempty nonnegative integers")
        if capture_behavior and (prompt_token_ids is None or n != 1 or type(seed) is not int):
            raise SamplingEvidenceError("Behavior capture requires exact token IDs, n=1 and an integer seed")
        try:
            await self._ensure_client()
        except Exception as exc:
            if capture_behavior:
                raise SamplingEvidenceError("Behavior capture client initialization failed") from exc
            raise
        request_options = {"headers": {"X-Libra-Capture-Behavior": "1"}} if capture_behavior else {}

        payload = {
            "model": self.model_path,
            "prompt": prompt_token_ids if prompt_token_ids is not None else prompt,
            "max_tokens": max_new_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "n": n,
            "logprobs": 1,
        }
        if seed is not None:
            payload["seed"] = int(seed)
        if stop is not None:
            payload["stop"] = stop
        include_stop = kwargs.pop("include_stop_str_in_output", None)
        if capture_behavior or include_stop is not None:
            payload["include_stop_str_in_output"] = True if include_stop is None else bool(include_stop)
        if capture_behavior:
            payload["return_tokens_as_token_ids"] = True
        if "ignore_eos" in kwargs:
            ignore_eos = kwargs.pop("ignore_eos")
            payload["ignore_eos"] = bool(ignore_eos)
        if "min_tokens" in kwargs:
            min_tokens = kwargs.pop("min_tokens")
            if min_tokens is not None:
                payload["min_tokens"] = int(min_tokens)
        kv_transfer_params = kwargs.pop("kv_transfer_params", None)
        if kv_transfer_params is not None:
            if not isinstance(kv_transfer_params, dict):
                error = SamplingEvidenceError if capture_behavior else ValueError
                raise error("kv_transfer_params must be a dictionary")
            payload["kv_transfer_params"] = kv_transfer_params
        bootstrap_host = kwargs.pop("bootstrap_host", None)
        bootstrap_port = kwargs.pop("bootstrap_port", None)
        bootstrap_room = kwargs.pop("bootstrap_room", None)
        if bootstrap_host:
            payload["bootstrap_host"] = str(bootstrap_host)
        if bootstrap_port is not None and int(bootstrap_port) > 0:
            payload["bootstrap_port"] = int(bootstrap_port)
        if bootstrap_room is not None:
            payload["bootstrap_room"] = int(bootstrap_room)
        # Keep the engine forward-compatible with workflow-level generation
        # options that are not understood by the OpenAI-compatible endpoint.
        # Known endpoint options are promoted explicitly above; unknown options
        # are intentionally ignored instead of crashing the rollout loop.
        measure_first_token_latency = bool(kwargs.pop("measure_first_token_latency", False))

        try:
            if measure_first_token_latency and n == 1 and not capture_behavior and kv_transfer_params is None:
                return await self._generate_with_token_timing(payload)
            try:
                response = await self.http_client.post(
                    self.completions_url,
                    json=payload, **request_options,
                )
            except (httpx.ReadError, httpx.RemoteProtocolError) as error:
                if (
                    isinstance(error, httpx.RemoteProtocolError)
                    and str(error) != "Server disconnected without sending a response."
                ):
                    raise
                logger.warning("Retrying completion once after HTTP disconnect: %r (url=%s)",
                               error, self.completions_url)
                response = await self.http_client.post(
                    self.completions_url,
                    json=payload, **request_options,
                )

            if (
                response.status_code == 400
                and "not JSON compliant: nan" in response.text
                and "logprobs" in payload
                and not capture_behavior
            ):
                logger.warning(
                    "Retrying completion without logprobs after JSON NaN error (url=%s)",
                    self.completions_url,
                )
                payload.pop("logprobs", None)
                response = await self.http_client.post(
                    self.completions_url,
                    json=payload, **request_options,
                )

            if response.status_code != 200:
                error_text = response.text
                raise RuntimeError(
                    f"Generation failed: status={response.status_code}, {error_text}"
                )

            result = response.json()
            parsed = self._parse_response(result)
            revision = response.headers.get("x-libra-optimizer-revision")
            if revision is not None:
                try:
                    parsed["sample_revision"] = int(revision)
                except (TypeError, ValueError) as exc:
                    raise SamplingEvidenceError("Invalid actual sampling revision") from exc
                if parsed["sample_revision"] < 0:
                    raise SamplingEvidenceError("Invalid actual sampling revision")
            elif capture_behavior:
                raise SamplingEvidenceError("Server omitted actual sampling revision")
            if capture_behavior:
                choices = result.get("choices")
                trace = choices[0].get("libra_behavior") if isinstance(choices, list) and len(choices) == 1 else None
                if not isinstance(trace, dict):
                    raise SamplingEvidenceError("Server omitted sampler token evidence")
                parsed["behavior_trace"] = trace
                validate_behavior_trace(
                    parsed, prompt_token_ids, seed=seed, temperature=temperature,
                    top_p=top_p, output_limit=max_new_tokens,
                )
                parsed["behavior_trace"] = ValidatedBehaviorTrace(trace)
                parsed["tokens"] = list(trace["output_token_ids"])
                parsed["logprobs"] = list(trace["logprobs"])
            return parsed

        except Exception as e:
            logger.error(
                "Generation request failed: %s: %r "
                "(prompt_chars=%d, max_new_tokens=%d, url=%s)",
                type(e).__name__,
                e,
                len(prompt or ""),
                max_new_tokens,
                self.completions_url,
            )
            if capture_behavior and not isinstance(e, SamplingEvidenceError):
                raise SamplingEvidenceError(
                    f"Behavior capture failed: {type(e).__name__}: {e}"
                ) from e
            raise

    async def _generate_with_token_timing(self, payload: dict[str, Any]) -> dict[str, Any]:
        started = time.perf_counter()
        payload["stream"] = True
        text_parts: list[str] = []
        tokens: list[str] = []
        logprobs: list[float | None] = []
        first_token_latency = None
        finish_reason = None
        async with self.http_client.stream("POST", self.completions_url, json=payload) as response:
            if response.status_code != 200:
                error = (await response.aread()).decode(errors="replace")
                raise RuntimeError(f"Generation failed: status={response.status_code}, {error}")
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                for choice in json.loads(data).get("choices") or []:
                    delta = choice.get("text") or ""
                    scores = choice.get("logprobs") or {}
                    chunk_tokens = scores.get("tokens") or []
                    if first_token_latency is None and (delta or chunk_tokens):
                        first_token_latency = time.perf_counter() - started
                    text_parts.append(delta)
                    tokens.extend(chunk_tokens)
                    logprobs.extend(scores.get("token_logprobs") or [])
                    finish_reason = choice.get("finish_reason") or finish_reason
            revision = response.headers.get("x-libra-optimizer-revision")

        if finish_reason is None:
            raise RuntimeError("Generation stream ended without a completion")
        parsed = self._parse_response({"choices": [{
            "text": "".join(text_parts),
            "finish_reason": finish_reason,
            "logprobs": {"tokens": tokens, "token_logprobs": logprobs},
        }]})
        parsed.update(
            request_started_monotonic=started,
            first_token_latency_s=first_token_latency,
            request_e2e_latency_s=time.perf_counter() - started,
        )
        if revision is not None:
            parsed["sample_revision"] = int(revision)
        return parsed

    async def prefill_only(
        self,
        prompt: str,
        *,
        kv_transfer_backend: str = "vllm_kv_transfer",
        remote_host: str = "",
        remote_port: int = 0,
        bootstrap_room: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run single-token Prefill stage and initiate KV cache transfer."""
        call_kwargs = dict(kwargs)
        if kv_transfer_backend == "vllm_kv_transfer":
            call_kwargs["min_tokens"] = 1
            call_kwargs["kv_transfer_params"] = {
                "do_remote_decode": True,
                "do_remote_prefill": False,
                "remote_engine_id": None,
                "remote_block_ids": None,
                "remote_host": remote_host,
                "remote_port": int(remote_port),
            }
        elif kv_transfer_backend == "sglang_bootstrap":
            call_kwargs["bootstrap_host"] = remote_host
            call_kwargs["bootstrap_port"] = int(remote_port)
            if bootstrap_room is not None:
                call_kwargs["bootstrap_room"] = int(bootstrap_room)
        return await self.generate(prompt=prompt, max_new_tokens=1, **call_kwargs)

    async def decode_with_kv(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 1024,
        kv_transfer_backend: str = "vllm_kv_transfer",
        prefill_kv_params: dict[str, Any] | None = None,
        bootstrap_host: str = "",
        bootstrap_port: int = 0,
        bootstrap_room: int | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Run Decode stage pulling remote KV cache produced by Prefill."""
        call_kwargs = dict(kwargs)
        if kv_transfer_backend == "vllm_kv_transfer":
            decode_kv_params = dict(prefill_kv_params or {})
            decode_kv_params.update({
                "do_remote_prefill": True,
                "do_remote_decode": False,
            })
            call_kwargs["kv_transfer_params"] = decode_kv_params
        elif kv_transfer_backend == "sglang_bootstrap":
            call_kwargs["bootstrap_host"] = bootstrap_host
            call_kwargs["bootstrap_port"] = int(bootstrap_port)
            if bootstrap_room is not None:
                call_kwargs["bootstrap_room"] = int(bootstrap_room)
        return await self.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            **call_kwargs,
        )

    async def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        n: int = 1,
    ) -> list[dict[str, Any]]:
        """Generate batch."""
        tasks = [
            self.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                n=n,
            )
            for prompt in prompts
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        valid_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.warning(f"Prompt {i} Generation failed: {result}")
                continue
            valid_results.append(result)

        return valid_results

    async def wait_for_cpu_offload(self, key: str, source_tp: int, timeout: float = 30.0):
        """Await only the portion of offload not hidden by tool execution."""
        await self._ensure_client()
        deadline = time.monotonic() + timeout
        while True:
            response = await self.http_client.get(
                f"{self.base_url}/libra/kv/{key}", params={"source_tp": source_tp},
            )
            response.raise_for_status()
            status = response.json()
            if status.get("ready"):
                return status
            if time.monotonic() >= deadline:
                raise TimeoutError("CPU KV offload did not become ready")
            await asyncio.sleep(0.01)

    async def release_cpu_offload(self, key: str):
        await self._ensure_client()
        response = await self.http_client.delete(f"{self.base_url}/libra/kv/{key}")
        response.raise_for_status()

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    def _parse_response(self, response: dict) -> dict[str, Any]:
        """Parse response."""
        if not isinstance(response, dict):
            raise ValueError(f"Invalid response type: {type(response).__name__}")

        choices = response.get("choices", [])
        if not choices:
            raise ValueError("Empty response")

        choice = choices[0]
        if not isinstance(choice, dict):
            raise ValueError(f"Invalid choice type: {type(choice).__name__}")

        text = choice.get("text", "")
        logprobs_data = choice.get("logprobs", {})
        if logprobs_data is None:
            logger.warning("vLLM response omitted token logprobs; keeping generated text")
            logprobs_data = {}
        elif not isinstance(logprobs_data, dict):
            logger.warning(
                "vLLM response returned non-dict logprobs (%s); keeping generated text",
                type(logprobs_data).__name__,
            )
            logprobs_data = {}

        tokens = logprobs_data.get("tokens") or []
        token_logprobs = logprobs_data.get("token_logprobs") or []

        parsed = {
            "text": text or "",
            "tokens": tokens,
            "logprobs": token_logprobs,
            "finish_reason": choice.get("finish_reason", "length"),
        }
        usage = response.get("usage")
        if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
            parsed["completion_tokens"] = int(usage["completion_tokens"])
        if isinstance(response.get("kv_transfer_params"), dict):
            parsed["kv_transfer_params"] = response["kv_transfer_params"]
        return parsed

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    def __del__(self):
        """Del."""
        if self.http_client is not None and not self.http_client.is_closed:
            try:
                loop = asyncio.get_event_loop()
                if loop.is_running():
                    loop.create_task(self.http_client.aclose())
                else:
                    loop.run_until_complete(self.http_client.aclose())
            except Exception:
                pass


class MultiInstanceRolloutEngine:
    """Multi instance rollout engine implementation."""

    def __init__(
        self,
        host: str = "127.0.0.1",
        base_port: int = 8000,
        num_instances: int = 1,
        model_path: str = "",
        endpoints: list[str] | None = None,
    ):
        self.model_path = model_path
        self.engines: list[VLLMRolloutEngine] = []

        if endpoints:

            for ep in endpoints:
                ep = ep.strip()
                if ":" in ep:
                    h, p = ep.rsplit(":", 1)
                    engine = VLLMRolloutEngine(
                        host=h, port=int(p), model_path=model_path
                    )
                else:
                    raise ValueError(f"Invalid endpoint format: '{ep}', expected 'host:port'")
                self.engines.append(engine)
            self.num_instances = len(self.engines)
            self.host = "multi-host"
            self.base_port = 0
            logger.info(
                f"MultiInstanceRolloutEngine (multi-host): {self.num_instances} instances, "
                f"endpoints: {[e.base_url for e in self.engines]}"
            )
        else:

            self.host = host
            self.base_port = base_port
            self.num_instances = max(1, num_instances)
            for i in range(self.num_instances):
                engine = VLLMRolloutEngine(
                    host=host,
                    port=base_port + i,
                    model_path=model_path,
                )
                self.engines.append(engine)
            logger.info(
                f"MultiInstanceRolloutEngine (single-host): {self.num_instances} instances, "
                f"port{base_port}-{base_port + self.num_instances - 1}"
            )


        self._counter = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    def _next_engine(self) -> VLLMRolloutEngine:
        """Next engine."""
        with self._lock:
            engine = self.engines[self._counter % self.num_instances]
            self._counter += 1
        return engine

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    def wait_for_ready(self, timeout: float = 300.0):
        """Wait for ready."""
        for i, engine in enumerate(self.engines):
            logger.info(f"Waiting for vLLM instance {i}/{self.num_instances} to become ready...")
            engine.wait_for_ready(timeout=timeout)
        logger.info(f"All {self.num_instances} vLLM instances are ready")

    async def close(self):
        """Close."""
        for engine in self.engines:
            await engine.close()

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    async def generate(
        self,
        prompt: str,
        max_new_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        n: int = 1,
        input_tokens: int = 0,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate."""
        engine = self._next_engine()
        return await engine.generate(
            prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            n=n,
            input_tokens=input_tokens,
            **kwargs,
        )

    async def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int = 1024,
        temperature: float = 1.0,
        top_p: float = 1.0,
        n: int = 1,
    ) -> list[dict[str, Any]]:
        """Generate batch."""
        tasks = [
            self.generate(
                prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                n=n,
            )
            for prompt in prompts
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        valid_results = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                logger.warning(f"Prompt {i} Generation failed: {result}")
                continue
            valid_results.append(result)

        return valid_results

    # ------------------------------------------------------------------

    # ------------------------------------------------------------------

    @property
    def instance_urls(self) -> list[str]:
        """Instance urls."""
        return [e.base_url for e in self.engines]

    def __repr__(self):
        return (
            f"MultiInstanceRolloutEngine("
            f"instances={self.num_instances}, "
            f"ports={self.base_port}-{self.base_port + self.num_instances - 1})"
        )
