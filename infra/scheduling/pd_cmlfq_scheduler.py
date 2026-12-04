"""Two-level decoupled C-MLFQ scheduler for PD-disaggregated rollout."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
import logging
import os
from pathlib import Path
from typing import Any
import uuid

from RL_Framework.infra.scheduling.base import (
    DEFAULT_EXPECTED_OUTPUT_TOKENS,
    InstanceHandle,
    SchedulingResult,
)
from RL_Framework.infra.scheduling.cmlfq_prefix_tree import CausalPrefixTree
from RL_Framework.infra.scheduling.cmlfq_scheduler import (
    CMLFQRequestState,
    CMLFQScheduler,
)
from RL_Framework.infra.scheduling.cmlfq_tool_state import (
    DefaultToolStateExtractor,
    ToolStateExtractor,
)

logger = logging.getLogger(__name__)


class PDCMLFQScheduler(CMLFQScheduler):
    """Two-level decoupled C-MLFQ scheduler for Prefill/Decode disaggregation.

    - Prefill (P) routing: prioritizes Prefix Cache hit reuse and minimum
      pending token load while respecting queue limits to avoid hotspots.
    - Decode (D) routing: uses C-MLFQ causal prefix-tree remaining-length
      prediction combined with KV-capacity soft filtering, long-tail
      staggering, and Global NC lexicographic ``(active_requests, active_tokens)``
      balancing to prevent GPU KV retraction.
    """

    def __init__(
        self,
        buckets: dict[str, dict] | None = None,
        bucket_thresholds: dict[str, int] | None = None,
        tool_state_extractor: ToolStateExtractor | None = None,
        prefix_tree: CausalPrefixTree | None = None,
        load_balance_strategy: str = "least_connections",
        max_queue_length: int = 100,
        enable_fallback: bool = True,
        rebuild_interval: int = 50,
        max_recent_trajectories: int = 5000,
        tree_path: str = "",
        tree_persist_interval: int = 1,
        shared_load_dir: str = "",
        shared_load_ttl_s: float = 60.0,
        shared_load_heartbeat_s: float = 10.0,
        kv_transfer_backend: str = "vllm_kv_transfer",
        prefill_prefix_cache_max_entries: int = 8192,
        decode_growth_budget_tokens: int = 2048,
        decode_long_tail_threshold_tokens: int = 4096,
    ):
        super().__init__(
            buckets=buckets,
            bucket_thresholds=bucket_thresholds,
            tool_state_extractor=tool_state_extractor,
            prefix_tree=prefix_tree,
            load_balance_strategy=load_balance_strategy,
            max_queue_length=max_queue_length,
            enable_fallback=enable_fallback,
            rebuild_interval=rebuild_interval,
            max_recent_trajectories=max_recent_trajectories,
            tree_path=tree_path,
            tree_persist_interval=tree_persist_interval,
            shared_load_dir=shared_load_dir,
            shared_load_ttl_s=shared_load_ttl_s,
            shared_load_heartbeat_s=shared_load_heartbeat_s,
        )
        self.name = "PD-CMLFQ"
        self.kv_transfer_backend = kv_transfer_backend
        self.prefill_prefix_cache_max_entries = max(
            64, int(prefill_prefix_cache_max_entries)
        )
        self.decode_growth_budget_tokens = max(0, int(decode_growth_budget_tokens))
        self.decode_long_tail_threshold_tokens = max(
            1, int(decode_long_tail_threshold_tokens)
        )

        # prompt_id -> (prefill_instance_index, cached_prompt_tokens)
        self._prefill_prefix_cache: OrderedDict[str, tuple[int, int]] = OrderedDict()
        # decode_instance_index -> count of active long-tail requests
        self._decode_long_tail_active: dict[int, int] = defaultdict(int)
        # request_id -> PD tracking metadata
        self._active_pd_requests: dict[str, dict[str, Any]] = {}

        logger.info(
            "[PDCMLFQScheduler] initialized: backend=%s, "
            "prefix_cache_max=%d, growth_budget=%d, long_tail_threshold=%d",
            self.kv_transfer_backend,
            self.prefill_prefix_cache_max_entries,
            self.decode_growth_budget_tokens,
            self.decode_long_tail_threshold_tokens,
        )

    # ------------------------------------------------------------------
    # Candidate pool & prediction helpers
    # ------------------------------------------------------------------

    def _get_role_instances(self, role: str) -> list[InstanceHandle]:
        """Return ready instances for ``role``, falling back to colocated."""
        dedicated = [
            h for h in self._instances
            if h.is_ready and getattr(h, "role", "colocated") == role
        ]
        if dedicated:
            return dedicated
        colocated = [
            h for h in self._instances
            if h.is_ready and getattr(h, "role", "colocated") == "colocated"
        ]
        if colocated:
            return colocated
        if self._enable_fallback:
            return [h for h in self._instances if h.is_ready]
        return []

    def _predict_remaining_length(
        self,
        prompt_id: str,
        input_tokens: int,
        max_new_tokens: int = 0,
    ) -> float:
        """Predict remaining decode tokens via C-MLFQ causal prefix tree."""
        del input_tokens
        predicted: float | None = None
        if self.prefix_tree is not None:
            node = self.prefix_tree.lookup_with_fallback(prompt_id, [])
            if node is not None and node.visit_count > 0:
                if node.mean_remaining_length > 0 or node.p90_remaining_length > 0:
                    predicted = max(
                        float(node.mean_remaining_length),
                        0.5 * float(node.mean_remaining_length)
                        + 0.5 * float(node.p90_remaining_length),
                    )
        if predicted is None or predicted <= 0:
            if max_new_tokens > 0:
                predicted = float(min(max_new_tokens, DEFAULT_EXPECTED_OUTPUT_TOKENS))
            else:
                predicted = float(DEFAULT_EXPECTED_OUTPUT_TOKENS)
        elif max_new_tokens > 0:
            predicted = min(predicted, float(max_new_tokens))
        return max(1.0, float(predicted))

    def _record_prefill_prefix_cache(
        self,
        prompt_id: str,
        instance_index: int,
        prompt_tokens: int,
    ) -> None:
        if not prompt_id or prompt_tokens <= 0:
            return
        self._prefill_prefix_cache[prompt_id] = (int(instance_index), int(prompt_tokens))
        self._prefill_prefix_cache.move_to_end(prompt_id)
        while len(self._prefill_prefix_cache) > self.prefill_prefix_cache_max_entries:
            self._prefill_prefix_cache.popitem(last=False)

    # ------------------------------------------------------------------
    # Two-level decoupled P / D routing
    # ------------------------------------------------------------------

    def select_prefill_instance(
        self,
        input_tokens: int,
        prompt_id: str = "",
    ) -> tuple[InstanceHandle | None, int]:
        """Select a Prefill instance by Prefix Cache hit + min pending tokens."""
        candidates = self._get_role_instances("prefill")
        if not candidates:
            return None, 0

        if self._max_queue_length > 0:
            under_limit = [
                h for h in candidates if h.active_requests < self._max_queue_length
            ]
            if under_limit:
                candidates = under_limit

        cached_entry = self._prefill_prefix_cache.get(prompt_id) if prompt_id else None
        if cached_entry is not None:
            self._prefill_prefix_cache.move_to_end(prompt_id)
        cached_idx, cached_tokens = cached_entry if cached_entry is not None else (-1, 0)

        best_handle: InstanceHandle | None = None
        best_reusable = 0
        best_key: tuple[int, int, int, int] | None = None

        for inst in candidates:
            reusable = (
                min(max(0, int(input_tokens)), cached_tokens)
                if (prompt_id and cached_idx == inst.index)
                else 0
            )
            effective_pending = max(0, inst.active_tokens + int(input_tokens) - reusable)
            key = (
                effective_pending,
                0 if reusable > 0 else 1,
                inst.active_requests,
                inst.index,
            )
            if best_key is None or key < best_key:
                best_key = key
                best_handle = inst
                best_reusable = reusable

        return best_handle, best_reusable

    def select_decode_instance(
        self,
        input_tokens: int,
        predicted_remaining_tokens: float,
    ) -> tuple[InstanceHandle | None, bool]:
        """Select a Decode instance with KV capacity filter, long-tail staggering, and Global NC."""
        candidates = self._get_role_instances("decode")
        if not candidates:
            return None, False

        if self._max_queue_length > 0:
            under_limit = [
                h for h in candidates if h.active_requests < self._max_queue_length
            ]
            if under_limit:
                candidates = under_limit

        # KV capacity soft filter with growth budget to avoid KV retraction.
        capacitated = [
            h for h in candidates
            if h.kv_capacity_tokens <= 0
            or (
                h.active_tokens + max(0, int(input_tokens)) + self.decode_growth_budget_tokens
                <= h.kv_capacity_tokens
            )
        ]
        if capacitated:
            candidates = capacitated

        is_long_tail = (
            float(predicted_remaining_tokens) >= self.decode_long_tail_threshold_tokens
        )
        has_hetero_tp = len({h.tp_degree for h in candidates}) > 1

        if has_hetero_tp:
            if is_long_tail:
                chosen = min(
                    candidates,
                    key=lambda h: (
                        -h.tp_degree,
                        self._decode_long_tail_active.get(h.index, 0),
                        h.active_requests,
                        h.active_tokens,
                        h.index,
                    ),
                )
            else:
                chosen = min(
                    candidates,
                    key=lambda h: (
                        h.tp_degree,
                        h.active_requests,
                        h.active_tokens,
                        h.index,
                    ),
                )
        elif is_long_tail:
            chosen = min(
                candidates,
                key=lambda h: (
                    self._decode_long_tail_active.get(h.index, 0),
                    h.active_requests,
                    h.active_tokens,
                    h.index,
                ),
            )
        else:
            # Global NC: lexicographic min (active_requests N, context_len C).
            chosen = min(
                candidates,
                key=lambda h: (
                    h.active_requests,
                    h.active_tokens,
                    h.index,
                ),
            )

        return chosen, is_long_tail

    # ------------------------------------------------------------------
    # Schedule / Release / Finish lifecycle
    # ------------------------------------------------------------------

    def schedule(
        self,
        input_tokens: int,
        prompt_id: str = "",
        n_samples: int = 1,
        epoch: int = -1,
        max_new_tokens: int = 1024,
    ) -> SchedulingResult:
        """Schedule a request across decoupled Prefill and Decode instances."""
        del n_samples, epoch
        request_id = uuid.uuid4().hex
        prompt_toks = max(0, int(input_tokens))

        with self._lock:
            self._stats.total_requests += 1
            predicted_remaining = self._predict_remaining_length(
                prompt_id=prompt_id,
                input_tokens=prompt_toks,
                max_new_tokens=max_new_tokens,
            )

            p_handle, reusable = self.select_prefill_instance(
                input_tokens=prompt_toks,
                prompt_id=prompt_id,
            )
            d_handle, is_long_tail = self.select_decode_instance(
                input_tokens=prompt_toks,
                predicted_remaining_tokens=predicted_remaining,
            )

            if p_handle is None or d_handle is None:
                self._stats.failed_routes += 1
                return SchedulingResult(
                    instance_index=-1,
                    tp_degree=0,
                    category="long" if is_long_tail else "short",
                    is_fallback=False,
                    reason="no_available_pd_instance",
                    prompt_id=prompt_id,
                    request_id="",
                    predicted_remaining_tokens=predicted_remaining,
                )

            p_prompt_delta = max(0, prompt_toks - reusable)
            p_expected_out = 1
            p_reserved = p_prompt_delta + p_expected_out
            p_handle.inc_active(
                prompt_tokens=p_prompt_delta,
                expected_output_tokens=p_expected_out,
            )

            d_expected_out = max(1, int(round(predicted_remaining)))
            d_reserved = prompt_toks + d_expected_out
            d_handle.inc_active(
                prompt_tokens=prompt_toks,
                expected_output_tokens=d_expected_out,
            )

            if is_long_tail:
                self._decode_long_tail_active[d_handle.index] += 1

            category = "long" if is_long_tail else "short"
            is_colocated_fallback = (
                getattr(p_handle, "role", "colocated") == "colocated"
                or getattr(d_handle, "role", "colocated") == "colocated"
            )
            if is_colocated_fallback:
                self._stats.fallback_routes += 1
            else:
                self._stats.preferred_routes += 1
            self._stats.category_counts[category] += 1
            self._stats.category_tp_counts[category][d_handle.tp_degree] += 1

            self._active_pd_requests[request_id] = {
                "p_idx": p_handle.index,
                "d_idx": d_handle.index,
                "p_reserved": p_reserved,
                "d_reserved": d_reserved,
                "p_released": False,
                "is_long_tail": is_long_tail,
                "prompt_id": prompt_id,
                "input_tokens": prompt_toks,
            }
            self._request_states[request_id] = CMLFQRequestState(
                request_id=request_id,
                prompt_id=prompt_id,
                current_bucket=category,
                current_instance_index=d_handle.index,
            )

            reason = (
                f"pd_cmlfq(p={p_handle.index},d={d_handle.index},"
                f"reuse={reusable},pred_rem={predicted_remaining:.0f},"
                f"long_tail={is_long_tail})"
            )
            return SchedulingResult(
                instance_index=d_handle.index,
                tp_degree=d_handle.tp_degree,
                category=category,
                is_fallback=is_colocated_fallback,
                reason=reason,
                prompt_id=prompt_id,
                request_id=request_id,
                reserved_tokens=d_reserved,
                prefill_instance_index=p_handle.index,
                decode_instance_index=d_handle.index,
                predicted_remaining_tokens=predicted_remaining,
                prefill_reserved_tokens=p_reserved,
            )

    def release_prefill(self, request_id: str) -> None:
        """Idempotently release Prefill-side load right after KV transfer completes."""
        with self._lock:
            meta = self._active_pd_requests.get(request_id)
            if meta is None or meta["p_released"]:
                return
            meta["p_released"] = True
            p_handle = self.get_instance_handle(meta["p_idx"])
            if p_handle is not None:
                p_handle.dec_active(meta["p_reserved"])
            self._record_prefill_prefix_cache(
                prompt_id=meta["prompt_id"],
                instance_index=meta["p_idx"],
                prompt_tokens=meta["input_tokens"],
            )

    def get_request_route(self, request_id: str) -> SchedulingResult | None:
        """Get active PD route metadata for ``request_id``."""
        with self._lock:
            meta = self._active_pd_requests.get(request_id)
            req_state = self._request_states.get(request_id)
            if meta is None or req_state is None:
                return None
            d_handle = self.get_instance_handle(meta["d_idx"])
            if d_handle is None:
                return None
            return SchedulingResult(
                instance_index=d_handle.index,
                tp_degree=d_handle.tp_degree,
                category=req_state.current_bucket,
                is_fallback=False,
                reason="pd_cmlfq_resume",
                prompt_id=req_state.prompt_id,
                request_id=request_id,
                reserved_tokens=meta["d_reserved"],
                prefill_instance_index=meta["p_idx"],
                decode_instance_index=meta["d_idx"],
                prefill_reserved_tokens=meta["p_reserved"],
            )

    def finish_request(
        self,
        request_id: str,
        total_output_tokens: int,
        *,
        generated_tokens: int | None = None,
    ) -> None:
        """Finish request, release any remaining P/D reservations, and update C-MLFQ tree."""
        self.release_prefill(request_id)
        with self._lock:
            meta = self._active_pd_requests.pop(request_id, None)
            if meta is not None:
                d_handle = self.get_instance_handle(meta["d_idx"])
                if d_handle is not None:
                    d_handle.dec_active(meta["d_reserved"])
                if meta["is_long_tail"]:
                    d_idx = meta["d_idx"]
                    self._decode_long_tail_active[d_idx] = max(
                        0, self._decode_long_tail_active.get(d_idx, 0) - 1
                    )
            req_state = self._request_states.pop(request_id, None)

        if req_state is None or not req_state.collected_return_states:
            return

        # Re-insert into parent state briefly so parent finish_request updates tree cleanly.
        self._request_states[request_id] = CMLFQRequestState(
            request_id=req_state.request_id,
            prompt_id=req_state.prompt_id,
            current_bucket=req_state.current_bucket,
            current_instance_index=-1,
            collected_return_states=req_state.collected_return_states,
            generated_tokens=req_state.generated_tokens,
            tool_return_token_positions=req_state.tool_return_token_positions,
            tool_return_generated_positions=req_state.tool_return_generated_positions,
            created_at=req_state.created_at,
            has_migrated=req_state.has_migrated,
        )
        super().finish_request(
            request_id,
            total_output_tokens,
            generated_tokens=generated_tokens,
        )

    def cancel_request(self, request_id: str) -> None:
        """Cancel an in-flight PD request and release both P and D accounting."""
        self.release_prefill(request_id)
        with self._lock:
            meta = self._active_pd_requests.pop(request_id, None)
            if meta is not None:
                d_handle = self.get_instance_handle(meta["d_idx"])
                if d_handle is not None:
                    d_handle.dec_active(meta["d_reserved"])
                if meta["is_long_tail"]:
                    d_idx = meta["d_idx"]
                    self._decode_long_tail_active[d_idx] = max(
                        0, self._decode_long_tail_active.get(d_idx, 0) - 1
                    )
            self._request_states.pop(request_id, None)

    def export_learned_state(self) -> dict:
        state = super().export_learned_state()
        state["pd_cmlfq"] = {
            "prefill_prefix_cache": list(self._prefill_prefix_cache.items()),
        }
        return state

    def import_learned_state(self, state: dict) -> None:
        super().import_learned_state(state)
        pd_state = state.get("pd_cmlfq") if isinstance(state, dict) else None
        if not isinstance(pd_state, dict):
            return
        cached = pd_state.get("prefill_prefix_cache")
        if isinstance(cached, list):
            self._prefill_prefix_cache.clear()
            for item in cached[-self.prefill_prefix_cache_max_entries:]:
                if (
                    isinstance(item, (list, tuple))
                    and len(item) == 2
                    and isinstance(item[1], (list, tuple))
                    and len(item[1]) == 2
                ):
                    prompt_id, (idx, tokens) = item[0], item[1]
                    self._prefill_prefix_cache[str(prompt_id)] = (int(idx), int(tokens))

    @classmethod
    def from_config(cls, hetero_config: Any) -> "PDCMLFQScheduler":
        """Create PDCMLFQScheduler from HeterogeneousRolloutConfig."""
        sched = hetero_config.scheduling
        buckets = getattr(sched, "cmlfq_buckets", None) or cls.DEFAULT_BUCKETS
        bucket_thresholds = {
            name: cfg.get("max_tokens", 5000)
            for name, cfg in buckets.items()
        }

        prefix_tree = CausalPrefixTree()
        tree_path = getattr(sched, "cmlfq_tree_path", "")
        if tree_path:
            path = Path(tree_path)
            suffix = path.suffix or ".json"
            stem = path.name[:-len(path.suffix)] if path.suffix else path.name
            rank = int(os.environ.get("RANK", "0"))
            rank_tree_path = path.with_name(f"{stem}.rank_{rank}{suffix}")
            try:
                prefix_tree.load(str(rank_tree_path))
            except FileNotFoundError:
                try:
                    prefix_tree.load(tree_path)
                except FileNotFoundError:
                    logger.warning(
                        "[PD-CMLFQ] prefix-tree files do not exist: %s, %s",
                        rank_tree_path,
                        tree_path,
                    )

        tool_state_extractor = DefaultToolStateExtractor(
            small_threshold=getattr(sched, "cmlfq_payload_small_threshold", 500),
            large_threshold=getattr(sched, "cmlfq_payload_large_threshold", 5000),
        )

        return cls(
            buckets=buckets,
            bucket_thresholds=bucket_thresholds,
            tool_state_extractor=tool_state_extractor,
            prefix_tree=prefix_tree,
            load_balance_strategy=sched.load_balance_strategy,
            max_queue_length=sched.max_queue_length,
            enable_fallback=sched.enable_fallback,
            rebuild_interval=getattr(sched, "cmlfq_rebuild_interval", 50),
            tree_path=tree_path,
            tree_persist_interval=getattr(sched, "cmlfq_tree_persist_interval", 1),
            shared_load_dir=getattr(sched, "cmlfq_shared_load_dir", ""),
            shared_load_ttl_s=getattr(sched, "cmlfq_shared_load_ttl_s", 60.0),
            shared_load_heartbeat_s=getattr(sched, "cmlfq_shared_load_heartbeat_s", 10.0),
            kv_transfer_backend=getattr(
                sched, "pd_kv_transfer_backend", "vllm_kv_transfer"
            ),
            prefill_prefix_cache_max_entries=getattr(
                sched, "pd_prefill_prefix_cache_max_entries", 8192
            ),
            decode_growth_budget_tokens=getattr(
                sched, "pd_decode_growth_budget_tokens", 2048
            ),
            decode_long_tail_threshold_tokens=getattr(
                sched, "pd_decode_long_tail_threshold_tokens", 4096
            ),
        )
