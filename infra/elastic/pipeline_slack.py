"""Pipeline Slack Window detection and deferred Tier-2 Core Pool rebuild controller (§4.4, §7.4).

In Libra's two-tier elastic architecture:
* **Tier 1 (Elastic Hybrid Pool)** absorbs short-term workload imbalances immediately
  by toggling complete DP replicas between rollout and training without stalling
  the Core Training Pool.
* **Tier 2 (Core Pool Reconstruction)** handles persistent workload shifts by
  rebuilding the Core Training Pool's internal parallelism strategy ``(TP, EP, PP, CP, DP)``
  and/or repartitioning Core Training and Core Rollout GPU pools. Because a Tier-2
  rebuild requires collective resharding and communicator reconstruction, Libra
  defers it until a natural **Pipeline Slack Window** — an interval in which
  training is already stalled awaiting fresh rollout batches — absorbing the
  reconfiguration latency inside the pipeline bubble.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from RL_Framework.infra.elastic.batch_partition import unique_group_members


@dataclass
class SlackWindowObservation:
    """Point-in-time measurement of rollout supply vs. training batch demand."""

    step: int
    boundary_point: str
    pipeline_attached: bool
    required_samples: int
    ready_samples: int
    deficit_samples: int
    required_groups: int = 0
    ready_groups: int = 0
    partial_ready_samples: float = 0.0
    running_tasks: int = 0
    enqueued_tasks: int = 0
    awaiting_rollout_batch: bool = False
    expected_rollout_batch_s: float = 0.0
    estimated_slack_s: float = 0.0
    live_stall_elapsed_s: float = 0.0
    estimated_rebuild_cost_s: float = 0.0
    required_slack_s: float = 0.0
    in_slack_window: bool = False
    trigger_reason: str = ""

    @property
    def deficit_ratio(self) -> float:
        if self.required_samples <= 0:
            return 0.0
        return max(0.0, min(1.0, self.deficit_samples / float(self.required_samples)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "step": int(self.step),
            "boundary_point": str(self.boundary_point),
            "pipeline_attached": bool(self.pipeline_attached),
            "required_samples": int(self.required_samples),
            "ready_samples": int(self.ready_samples),
            "deficit_samples": int(self.deficit_samples),
            "deficit_ratio": float(self.deficit_ratio),
            "required_groups": int(self.required_groups),
            "ready_groups": int(self.ready_groups),
            "partial_ready_samples": float(self.partial_ready_samples),
            "running_tasks": int(self.running_tasks),
            "enqueued_tasks": int(self.enqueued_tasks),
            "awaiting_rollout_batch": bool(self.awaiting_rollout_batch),
            "expected_rollout_batch_s": float(self.expected_rollout_batch_s),
            "estimated_slack_s": float(self.estimated_slack_s),
            "live_stall_elapsed_s": float(self.live_stall_elapsed_s),
            "estimated_rebuild_cost_s": float(self.estimated_rebuild_cost_s),
            "required_slack_s": float(self.required_slack_s),
            "in_slack_window": bool(self.in_slack_window),
            "trigger_reason": str(self.trigger_reason),
        }


@dataclass
class PendingTier2Rebuild:
    """Deferred Tier-2 Core Pool rebuild awaiting a natural Pipeline Slack Window."""

    queued_step: int
    latest_updated_step: int
    decision: Any
    candidate_plan: Any
    queued_at_monotonic: float = field(default_factory=time.monotonic)
    deferred_steps: int = 0
    requires_core_parallel_rebuild: bool = False
    requires_rollout_repartition: bool = False
    defer_history: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        plan_dict = (
            self.candidate_plan.to_dict()
            if hasattr(self.candidate_plan, "to_dict")
            else {}
        )
        return {
            "queued_step": int(self.queued_step),
            "latest_updated_step": int(self.latest_updated_step),
            "deferred_steps": int(self.deferred_steps),
            "age_s": max(0.0, time.monotonic() - self.queued_at_monotonic),
            "requires_core_parallel_rebuild": bool(self.requires_core_parallel_rebuild),
            "requires_rollout_repartition": bool(self.requires_rollout_repartition),
            "candidate_plan": plan_dict,
            "defer_history": list(self.defer_history[-8:]),
        }


class PipelineSlackDetector:
    """Detects natural Pipeline Slack Windows when training awaits fresh rollout batches."""

    def __init__(
        self,
        *,
        min_slack_window_s: float = 2.0,
        slack_absorption_ratio: float = 0.5,
        estimated_rebuild_cost_s: float = 10.0,
        live_stall_threshold_s: float = 0.20,
        ema_alpha: float = 0.3,
    ) -> None:
        self.min_slack_window_s = max(0.0, float(min_slack_window_s))
        self.slack_absorption_ratio = max(0.0, float(slack_absorption_ratio))
        self.estimated_rebuild_cost_s = max(0.0, float(estimated_rebuild_cost_s))
        self.live_stall_threshold_s = max(0.0, float(live_stall_threshold_s))
        self.ema_alpha = min(1.0, max(0.05, float(ema_alpha)))
        self._ema_rollout_batch_s: float | None = None
        self._ema_train_step_s: float | None = None
        self._lock = threading.Lock()

    def observe_step_timings(
        self,
        *,
        rollout_wait_s: float,
        train_step_s: float,
    ) -> None:
        """Update empirical step timing EMAs after a completed RL step."""
        r_val = max(0.0, float(rollout_wait_s))
        t_val = max(0.0, float(train_step_s))
        with self._lock:
            if t_val > 0.0:
                self._ema_train_step_s = (
                    t_val
                    if self._ema_train_step_s is None
                    else self.ema_alpha * t_val + (1.0 - self.ema_alpha) * self._ema_train_step_s
                )
            if r_val > 0.0:
                self._ema_rollout_batch_s = (
                    r_val
                    if self._ema_rollout_batch_s is None
                    else self.ema_alpha * r_val + (1.0 - self.ema_alpha) * self._ema_rollout_batch_s
                )

    def _resolve_expected_rollout_batch_s(
        self,
        *,
        current_plan: Any | None = None,
        candidate_plan: Any | None = None,
        fallback_rollout_s: float = 0.0,
    ) -> float:
        if current_plan is not None and getattr(current_plan, "t_rollout", 0.0) > 0:
            return float(current_plan.t_rollout)
        if fallback_rollout_s > 0.0:
            return float(fallback_rollout_s)
        with self._lock:
            if self._ema_rollout_batch_s is not None and self._ema_rollout_batch_s > 0:
                return float(self._ema_rollout_batch_s)
        if candidate_plan is not None and getattr(candidate_plan, "t_rollout", 0.0) > 0:
            return float(candidate_plan.t_rollout)
        return 0.0

    def _resolve_rebuild_cost_s(
        self,
        *,
        candidate_plan: Any | None = None,
        override_cost_s: float | None = None,
    ) -> float:
        if override_cost_s is not None and override_cost_s > 0:
            return float(override_cost_s)
        plan_cost = float(getattr(candidate_plan, "reconfiguration_cost_s", 0.0) or 0.0)
        if plan_cost > 0:
            return plan_cost
        return self.estimated_rebuild_cost_s

    def observe(
        self,
        *,
        step: int,
        boundary_point: str = "pre",
        dispatcher: Any | None = None,
        pending_grpo_groups: dict[str, list[Any]] | None = None,
        consumed_grpo_group_ids: set[str] | None = None,
        required_samples: int = 0,
        n_samples_per_group: int = 1,
        source_world_size: int = 1,
        current_plan: Any | None = None,
        candidate_plan: Any | None = None,
        rebuild_cost_s: float | None = None,
        live_stall_elapsed_s: float = 0.0,
        fallback_rollout_s: float = 0.0,
    ) -> SlackWindowObservation:
        """Inspect live rollout queues and Cost Evaluator forecasts for pipeline slack."""
        metrics_fn = getattr(dispatcher, "get_runtime_metrics", None) if dispatcher is not None else None
        if dispatcher is None or not callable(metrics_fn):
            return SlackWindowObservation(
                step=int(step),
                boundary_point=str(boundary_point),
                pipeline_attached=False,
                required_samples=max(0, int(required_samples)),
                ready_samples=0,
                deficit_samples=0,
                in_slack_window=True,
                trigger_reason="no_pipeline_attached",
            )

        d_metrics = dict(metrics_fn() or {})
        group_size = max(1, int(n_samples_per_group))
        src_world = max(1, int(source_world_size))
        local_required = max(0, int(required_samples))
        if local_required <= 0:
            staleness_mgr = getattr(dispatcher, "staleness_manager", None)
            local_required = int(getattr(staleness_mgr, "consumer_batch_size", 0) or 0)

        staleness_mgr = getattr(dispatcher, "staleness_manager", None)
        group_mode = bool(getattr(staleness_mgr, "group_reservations_enabled", False))

        ready_groups = 0
        required_groups = max(1, local_required // group_size) if local_required > 0 else 0
        partial_ready_local = 0.0
        ready_local = 0
        running_tasks = int(d_metrics.get("staleness_running", d_metrics.get("active_tasks", 0)) or 0)
        enqueued_tasks = int(d_metrics.get("pending_inputs", 0) or 0) + int(
            d_metrics.get("runner_input_queue", 0) or 0
        )

        if group_mode:
            reservations = list(d_metrics.get("group_reservations") or [])
            opt_rev = int(d_metrics.get("optimizer_revision", 0) or 0)
            max_stale = int(getattr(staleness_mgr, "max_staleness", 1) or 1)
            for grp in reservations:
                sample_rev = int(grp.get("sample_revision", opt_rev))
                if opt_rev - sample_rev > max_stale:
                    continue
                if bool(grp.get("ready", False)):
                    ready_groups += 1
                else:
                    partial_ready_local += float(max(0, int(grp.get("members_ready", 0))))
            ready_local = min(local_required, ready_groups * group_size)
        else:
            consumed = consumed_grpo_group_ids or set()
            complete_pending_samples = 0
            incomplete_samples = 0.0
            for gid, members in list((pending_grpo_groups or {}).items()):
                if str(gid) in consumed:
                    continue
                uniq = unique_group_members(members, group_size)
                if len(uniq) >= group_size:
                    ready_groups += 1
                    complete_pending_samples += group_size
                else:
                    incomplete_samples += float(len(uniq))
            peek_fn = getattr(dispatcher, "peek_ready_data", None)
            if callable(peek_fn):
                unfetched_ready = len(peek_fn())
            else:
                unfetched_ready = int(d_metrics.get("pending_results", 0) or 0)
            # Unfetched items in dispatcher._pending_results will form or complete groups.
            total_ready_pool = complete_pending_samples + unfetched_ready
            ready_groups = max(ready_groups, total_ready_pool // group_size)
            ready_local = min(local_required, (total_ready_pool // group_size) * group_size)
            leftover_unfetched = max(0, total_ready_pool - ready_local)
            partial_ready_local = incomplete_samples + float(leftover_unfetched)

        global_required = local_required * src_world
        global_ready = min(global_required, ready_local * src_world)
        global_deficit = max(0, global_required - global_ready)
        global_partial = min(float(global_deficit), partial_ready_local * src_world)

        awaiting_batch = global_deficit > 0
        expected_batch_s = self._resolve_expected_rollout_batch_s(
            current_plan=current_plan,
            candidate_plan=candidate_plan,
            fallback_rollout_s=fallback_rollout_s,
        )
        est_rebuild_s = self._resolve_rebuild_cost_s(
            candidate_plan=candidate_plan,
            override_cost_s=rebuild_cost_s,
        )
        required_slack_s = max(
            self.min_slack_window_s,
            self.slack_absorption_ratio * est_rebuild_s,
        )
        stall_s = max(0.0, float(live_stall_elapsed_s))

        if not awaiting_batch:
            return SlackWindowObservation(
                step=int(step),
                boundary_point=str(boundary_point),
                pipeline_attached=True,
                required_samples=global_required,
                ready_samples=global_ready,
                deficit_samples=0,
                required_groups=required_groups * src_world,
                ready_groups=ready_groups * src_world,
                partial_ready_samples=0.0,
                running_tasks=running_tasks,
                enqueued_tasks=enqueued_tasks,
                awaiting_rollout_batch=False,
                expected_rollout_batch_s=expected_batch_s,
                estimated_slack_s=0.0,
                live_stall_elapsed_s=stall_s,
                estimated_rebuild_cost_s=est_rebuild_s,
                required_slack_s=required_slack_s,
                in_slack_window=False,
                trigger_reason="batch_already_ready_no_slack",
            )

        # Effective remaining rollout work fraction (discounting completed group members by 0.5
        # because long-tail stragglers dominate remaining group completion time in agentic RL).
        effective_missing = max(0.0, float(global_deficit) - 0.5 * global_partial)
        remaining_fraction = (
            effective_missing / float(max(1, global_required))
            if global_required > 0
            else 0.0
        )
        estimated_slack_s = expected_batch_s * remaining_fraction + stall_s

        if stall_s >= self.live_stall_threshold_s and self.live_stall_threshold_s > 0.0:
            in_slack = True
            reason = "empirical_live_stall_slack_window"
        elif estimated_slack_s >= required_slack_s:
            in_slack = True
            reason = "proactive_ce_slack_window"
        else:
            in_slack = False
            reason = "insufficient_slack_window"

        return SlackWindowObservation(
            step=int(step),
            boundary_point=str(boundary_point),
            pipeline_attached=True,
            required_samples=global_required,
            ready_samples=global_ready,
            deficit_samples=global_deficit,
            required_groups=required_groups * src_world,
            ready_groups=ready_groups * src_world,
            partial_ready_samples=global_partial,
            running_tasks=running_tasks,
            enqueued_tasks=enqueued_tasks,
            awaiting_rollout_batch=True,
            expected_rollout_batch_s=expected_batch_s,
            estimated_slack_s=estimated_slack_s,
            live_stall_elapsed_s=stall_s,
            estimated_rebuild_cost_s=est_rebuild_s,
            required_slack_s=required_slack_s,
            in_slack_window=in_slack,
            trigger_reason=reason,
        )

    def probe_live_stall(
        self,
        *,
        probe_timeout_s: float,
        poll_interval_s: float = 0.02,
        **observe_kwargs: Any,
    ) -> SlackWindowObservation:
        """Confirm empirical pipeline stall when training enters batch collection without a ready batch.

        If a batch is already ready or proactive CE slack already qualifies, returns
        immediately with zero probe delay. Otherwise waits up to ``probe_timeout_s``
        while background rollout continues; if the batch is still incomplete once
        ``live_stall_threshold_s`` elapses, confirms an active Pipeline Slack Window.
        """
        initial = self.observe(live_stall_elapsed_s=0.0, **observe_kwargs)
        if not initial.pipeline_attached or not initial.awaiting_rollout_batch or initial.in_slack_window:
            return initial
        max_wait = max(0.0, float(probe_timeout_s))
        if max_wait <= 0.0:
            return initial

        started = time.monotonic()
        deadline = started + max_wait
        interval = max(0.005, min(float(poll_interval_s), max_wait))
        latest = initial
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                break
            time.sleep(min(interval, remaining))
            elapsed = time.monotonic() - started
            latest = self.observe(live_stall_elapsed_s=elapsed, **observe_kwargs)
            if not latest.awaiting_rollout_batch:
                latest.trigger_reason = "batch_arrived_during_probe_no_slack"
                return latest
            if latest.in_slack_window:
                return latest
        return latest


class Tier2SlackRebuildController:
    """Queues persistent Tier-2 Core Pool rebuilds and releases them into Pipeline Slack Windows."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._pending: PendingTier2Rebuild | None = None
        self._stats: dict[str, Any] = {
            "deferred_count": 0,
            "promoted_in_slack_count": 0,
            "promoted_max_defer_count": 0,
            "immediate_in_slack_count": 0,
            "executed_count": 0,
            "total_rebuild_elapsed_s": 0.0,
            "total_slack_absorbed_s": 0.0,
            "total_exposed_overhead_s": 0.0,
        }

    @property
    def has_pending(self) -> bool:
        with self._lock:
            return self._pending is not None

    def get_pending(self) -> PendingTier2Rebuild | None:
        with self._lock:
            return self._pending

    def clear_pending(self) -> PendingTier2Rebuild | None:
        with self._lock:
            prev = self._pending
            self._pending = None
            return prev

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = dict(self._stats)
            out["has_pending"] = self._pending is not None
            if self._pending is not None:
                out["pending"] = self._pending.to_dict()
            return out

    @staticmethod
    def classify_plan_changes(
        current_config: Any,
        candidate_plan: Any,
    ) -> tuple[bool, bool]:
        """Return ``(requires_core_parallel_rebuild, requires_rollout_repartition)``."""
        if candidate_plan is None:
            return False, False
        tc = getattr(candidate_plan, "train_config", None)
        core_changed = False
        if tc is not None:
            cur_tp = int(getattr(current_config, "train_tp_size", 1) or 1)
            cur_pp = int(getattr(current_config, "train_pp_size", 1) or 1)
            cur_cp = int(getattr(current_config, "train_cp_size", 1) or 1)
            cur_ep = int(getattr(current_config, "train_ep_size", 1) or 1)
            cur_gpus = int(getattr(current_config, "train_gpus", 0) or 0)
            core_changed = (
                int(getattr(tc, "tp", cur_tp)) != cur_tp
                or int(getattr(tc, "pp", cur_pp)) != cur_pp
                or int(getattr(tc, "cp", cur_cp)) != cur_cp
                or int(getattr(tc, "ep", cur_ep)) != cur_ep
                or (cur_gpus > 0 and int(getattr(candidate_plan, "train_gpus", cur_gpus)) != cur_gpus)
            )
        hetero = getattr(current_config, "heterogeneous_rollout", None)
        cur_rollout_tps = [
            int(inst.tp) for inst in (getattr(hetero, "instances", None) or [])
        ]
        cand_rollout_tps = list(getattr(candidate_plan, "rollout_tp_list", []) or [])
        cur_rollout_gpus = int(getattr(current_config, "rollout_gpus", 0) or 0)
        cand_rollout_gpus = int(getattr(candidate_plan, "rollout_gpus", cur_rollout_gpus) or 0)
        rollout_changed = (
            bool(cand_rollout_tps and cur_rollout_tps != cand_rollout_tps)
            or (cur_rollout_gpus > 0 and cand_rollout_gpus != cur_rollout_gpus)
        )
        return core_changed, rollout_changed

    def evaluate_post_boundary(
        self,
        *,
        step: int,
        decision: Any,
        current_config: Any,
        observation: SlackWindowObservation,
        defer_enabled: bool = True,
        max_defer_steps: int = 16,
        defer_forced: bool = False,
    ) -> tuple[bool, str]:
        """Decide whether a Tier-2 resource reconfiguration should defer at ``POST``.

        Returns ``(should_defer, reason)``. Tier-1 EHP membership adjustments
        never defer.
        """
        resource_perm = getattr(decision, "resource_should_reconfigure", None)
        is_tier2 = (
            bool(getattr(decision, "should_reconfigure", False))
            if resource_perm is None
            else bool(resource_perm)
        )
        candidate = getattr(decision, "candidate_plan", None)
        if not is_tier2 or candidate is None or not getattr(decision, "should_reconfigure", False):
            return False, "not_tier2_resource_reconfiguration"

        if not defer_enabled or not observation.pipeline_attached:
            self.clear_pending()
            return False, "slack_deferral_disabled_or_unattached"

        reason_str = str(getattr(decision, "reason", ""))
        if not defer_forced and reason_str in {"forced_reconfigure", "forced_runtime_reconfigure"}:
            self.clear_pending()
            return False, "explicit_forced_reconfigure"

        with self._lock:
            existing_deferred = (
                (int(step) - int(self._pending.queued_step))
                if self._pending is not None
                else 0
            )
            if observation.in_slack_window:
                self._pending = None
                self._stats["immediate_in_slack_count"] += 1
                return False, f"execute_in_slack:{observation.trigger_reason}"

            if max_defer_steps > 0 and existing_deferred >= max_defer_steps:
                self._pending = None
                self._stats["promoted_max_defer_count"] += 1
                return False, f"execute_max_defer_reached:{existing_deferred}"

            core_chg, rollout_chg = self.classify_plan_changes(current_config, candidate)
            entry_record = observation.to_dict()
            if self._pending is None:
                self._pending = PendingTier2Rebuild(
                    queued_step=int(step),
                    latest_updated_step=int(step),
                    decision=decision,
                    candidate_plan=candidate,
                    deferred_steps=1,
                    requires_core_parallel_rebuild=core_chg,
                    requires_rollout_repartition=rollout_chg,
                    defer_history=[entry_record],
                )
            else:
                self._pending.latest_updated_step = int(step)
                self._pending.decision = decision
                self._pending.candidate_plan = candidate
                self._pending.deferred_steps = max(
                    self._pending.deferred_steps + 1,
                    int(step) - int(self._pending.queued_step) + 1,
                )
                self._pending.requires_core_parallel_rebuild = core_chg
                self._pending.requires_rollout_repartition = rollout_chg
                self._pending.defer_history.append(entry_record)
            self._stats["deferred_count"] += 1
            return True, f"tier2_deferred_awaiting_pipeline_slack:{observation.trigger_reason}"

    def poll_pre_boundary_promotion(
        self,
        *,
        step: int,
        detector: PipelineSlackDetector,
        probe_timeout_s: float = 0.25,
        max_defer_steps: int = 16,
        **observe_kwargs: Any,
    ) -> tuple[Any | None, PendingTier2Rebuild | None, SlackWindowObservation | None]:
        """Check at step ``PRE`` boundary (before ``collect_batch``) if a slack window opened.

        Returns ``(promoted_decision, pending_record, observation)``. When no
        slack window is present and ``max_defer_steps`` has not been exceeded,
        returns ``(None, pending_record, observation)`` so training consumes the
        already-ready rollout batch immediately without stalling.
        """
        with self._lock:
            pending = self._pending
            if pending is None:
                return None, None, None
            candidate = pending.candidate_plan

        observation = detector.probe_live_stall(
            step=step,
            boundary_point="pre",
            candidate_plan=candidate,
            probe_timeout_s=probe_timeout_s,
            **observe_kwargs,
        )

        with self._lock:
            pending = self._pending
            if pending is None:
                return None, None, observation
            waited_steps = max(pending.deferred_steps, int(step) - int(pending.queued_step))
            max_reached = max_defer_steps > 0 and waited_steps >= max_defer_steps

            if not observation.in_slack_window and not max_reached:
                pending.deferred_steps = waited_steps + 1
                pending.defer_history.append(observation.to_dict())
                return None, pending, observation

            self._pending = None
            promotion_mode = (
                f"pipeline_slack_window:{observation.trigger_reason}"
                if observation.in_slack_window
                else f"max_defer_steps_reached:{waited_steps}"
            )
            if observation.in_slack_window:
                self._stats["promoted_in_slack_count"] += 1
            else:
                self._stats["promoted_max_defer_count"] += 1

            decision = pending.decision
            if hasattr(decision, "step"):
                decision.step = int(step)
            if hasattr(decision, "should_reconfigure"):
                decision.should_reconfigure = True
            if hasattr(decision, "resource_should_reconfigure"):
                decision.resource_should_reconfigure = True
            if hasattr(decision, "reason"):
                base_reason = str(getattr(decision, "reason", "reconfigure"))
                decision.reason = f"{base_reason}[promoted:{promotion_mode}]"
            if hasattr(candidate, "metadata") and isinstance(candidate.metadata, dict):
                candidate.metadata["tier2_slack_window"] = {
                    "promoted_at_step": int(step),
                    "queued_at_step": int(pending.queued_step),
                    "deferred_steps": int(waited_steps),
                    "promotion_mode": promotion_mode,
                    "observation": observation.to_dict(),
                }
            return decision, pending, observation

    def record_rebuild_execution(
        self,
        *,
        rebuild_elapsed_s: float,
        observation: SlackWindowObservation | None = None,
    ) -> dict[str, float]:
        """Account for how much Tier-2 rebuild latency was hidden inside the slack bubble."""
        elapsed = max(0.0, float(rebuild_elapsed_s))
        slack_s = (
            max(0.0, float(observation.estimated_slack_s))
            if observation is not None and observation.awaiting_rollout_batch
            else 0.0
        )
        absorbed = min(elapsed, slack_s)
        exposed = max(0.0, elapsed - absorbed)
        with self._lock:
            self._stats["executed_count"] += 1
            self._stats["total_rebuild_elapsed_s"] += elapsed
            self._stats["total_slack_absorbed_s"] += absorbed
            self._stats["total_exposed_overhead_s"] += exposed
        return {
            "rebuild_elapsed_s": elapsed,
            "estimated_slack_s": slack_s,
            "slack_absorbed_s": absorbed,
            "exposed_overhead_s": exposed,
            "absorption_fraction": (absorbed / elapsed) if elapsed > 0 else 1.0,
        }
