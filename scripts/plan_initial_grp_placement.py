#!/usr/bin/env python3
"""Choose the initial train/rollout split and whole-node placement with GRP."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from RL_Framework.config import AsyncRLConfig
from RL_Framework.scripts.materialize_r2e_cluster import (
    seed_cluster_config, materialize_planned_cluster,
)
from RL_Framework.infra.cost_model.preflight_planner import (
    PreflightPlanner,
    load_history_jsonl,
    synthetic_history,
)
from RL_Framework.infra.cost_model.startup_profile import (
    load_jsonl_rows,
    load_profile_summary,
    profile_jsonl_has_records,
    profile_metadata_matches,
    startup_profile_metadata,
    summarize_length_profile,
    write_profile_jsonl,
    write_profile_summary,
)


def load_startup_history(config, *, history_jsonl="", profile_dataset_jsonl="", profile_output_jsonl="",
                         profile_summary_json="", profile_sample_size=0, profile_strategy="",
                         profile_seed=None, profile_samples_per_prompt=0, allow_synthetic_fallback=False,
                         synthetic_requests=32, synthetic_input_len=1024, synthetic_output_len=2048):
    planner_cfg = config.global_resource_planner
    history = None
    history_source = "real_profile"
    history_path = history_jsonl
    profile_summary = {}
    if history_jsonl:
        history = load_history_jsonl(history_jsonl)
        if not history:
            raise ValueError(f"history-jsonl is empty: {history_jsonl}")
        profile_summary = summarize_length_profile(history)
    elif planner_cfg.startup_profile_enabled and (
        profile_dataset_jsonl or planner_cfg.startup_profile_dataset_jsonl
    ):
        profile_dataset = (
            profile_dataset_jsonl or planner_cfg.startup_profile_dataset_jsonl
        )
        sample_size = (
            profile_sample_size
            if profile_sample_size > 0
            else int(planner_cfg.startup_profile_sample_size)
        )
        strategy = profile_strategy or planner_cfg.startup_profile_strategy
        seed = (
            int(profile_seed)
            if profile_seed is not None
            else int(planner_cfg.startup_profile_seed)
        )
        samples_per_prompt = (
            profile_samples_per_prompt
            if profile_samples_per_prompt > 0
            else int(planner_cfg.startup_profile_samples_per_prompt)
        )
        profile_history_path = (
            profile_output_jsonl or planner_cfg.startup_profile_history_jsonl
        )
        profile_summary_path = (
            profile_summary_json or planner_cfg.startup_profile_summary_json
        )
        profile_metadata = startup_profile_metadata(
            dataset_jsonl=profile_dataset,
            model_path=config.model_path,
            tokenizer_path=(
                config.tokenizer_path if config.tokenizer_path else config.model_path
            ),
            sample_size=sample_size,
            strategy=strategy,
            seed=seed,
            samples_per_prompt=samples_per_prompt,
            max_new_tokens=config.max_new_tokens,
            max_seq_length=config.max_seq_length,
            r2e_max_turns=config.r2e_max_turns,
            r2e_max_prompt_tokens=config.r2e_max_prompt_tokens,
        )
        if profile_history_path:
            profile_history_file = Path(profile_history_path)
            if profile_jsonl_has_records(profile_history_file):
                existing_summary = (
                    load_profile_summary(profile_summary_path)
                    if profile_summary_path
                    else None
                )
                if (
                    not profile_summary_path
                    or existing_summary is None
                    or profile_metadata_matches(existing_summary, profile_metadata)
                ):
                    history = load_history_jsonl(profile_history_file)
                    if not history:
                        raise ValueError(
                            f"startup profile JSONL is empty: {profile_history_path}"
                        )
                    history_source = "cached_startup_profile"
                    profile_summary = summarize_length_profile(history)
                    profile_summary.update(profile_metadata)
                    profile_summary["reused"] = True
                    history_path = profile_history_path
                    if profile_summary_path:
                        write_profile_summary(profile_summary, profile_summary_path)
        if history is None:
            from transformers import AutoTokenizer

            from RL_Framework.workflow.r2e_gym_profile import build_r2e_gym_length_profile

            rows = load_jsonl_rows(profile_dataset)
            if not rows:
                raise ValueError(f"profile dataset is empty: {profile_dataset}")
            tokenizer = AutoTokenizer.from_pretrained(
                config.tokenizer_path if config.tokenizer_path else config.model_path,
                trust_remote_code=True,
            )
            if tokenizer.pad_token is None:
                tokenizer.pad_token = tokenizer.eos_token
            history = build_r2e_gym_length_profile(
                rows,
                tokenizer=tokenizer,
                sample_size=sample_size,
                strategy=strategy,
                seed=seed,
                samples_per_prompt=samples_per_prompt,
                max_turns=config.r2e_max_turns,
                max_new_tokens=config.max_new_tokens,
                max_seq_length=config.max_seq_length,
                max_prompt_tokens=config.r2e_max_prompt_tokens or None,
            )
            profile_summary = summarize_length_profile(history)
            profile_summary.update(profile_metadata)
            history_path = profile_history_path
            if profile_history_path:
                write_profile_jsonl(history, profile_history_path)
            if profile_summary_path:
                write_profile_summary(profile_summary, profile_summary_path)
    elif allow_synthetic_fallback or planner_cfg.startup_profile_allow_synthetic_fallback:
        history_source = "synthetic_fallback"
        history = synthetic_history(
            num_requests=synthetic_requests,
            input_len=synthetic_input_len,
            output_len=synthetic_output_len,
        )
        profile_summary = summarize_length_profile(history)
    else:
        raise ValueError(
            "initial GRP placement requires a real startup profile; pass "
            "--history-jsonl or --profile-dataset-jsonl, set "
            "global_resource_planner.startup_profile_dataset_jsonl, or explicitly "
            "enable --allow-synthetic-fallback"
        )
    return history, history_source, history_path, profile_summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-config", required=True)
    parser.add_argument("--placement-json", required=True)
    parser.add_argument("--host", action="append", required=True)
    parser.add_argument("--gpus-per-host", type=int, default=8)
    parser.add_argument("--history-jsonl", default="")
    parser.add_argument("--profile-dataset-jsonl", default="")
    parser.add_argument("--profile-output-jsonl", default="")
    parser.add_argument("--profile-summary-json", default="")
    parser.add_argument("--profile-sample-size", type=int, default=0)
    parser.add_argument("--profile-strategy", default="")
    parser.add_argument("--profile-seed", type=int, default=None)
    parser.add_argument("--profile-samples-per-prompt", type=int, default=0)
    parser.add_argument(
        "--allow-synthetic-fallback",
        action="store_true",
        help="Use synthetic lengths only when no real startup profile is provided",
    )
    parser.add_argument("--synthetic-requests", type=int, default=32)
    parser.add_argument("--synthetic-input-len", type=int, default=1024)
    parser.add_argument("--synthetic-output-len", type=int, default=2048)
    args = parser.parse_args()

    hosts = list(dict.fromkeys(args.host))
    if len(hosts) != len(args.host):
        raise ValueError("candidate hosts must be unique")
    if args.gpus_per_host <= 0:
        raise ValueError("gpus-per-host must be positive")

    config = AsyncRLConfig.from_yaml(args.config)
    config = seed_cluster_config(config, hosts, args.gpus_per_host)
    planner_cfg = config.global_resource_planner
    planner_cfg.initial_allocation_strategy = "grp"
    planner_cfg.fixed_train_gpus = 0
    planner_cfg.allocation_granularity_gpus = max(
        args.gpus_per_host, int(planner_cfg.allocation_granularity_gpus)
    )
    planner_cfg.min_train_gpus = max(args.gpus_per_host, planner_cfg.min_train_gpus)
    planner_cfg.min_rollout_gpus = max(
        args.gpus_per_host, planner_cfg.min_rollout_gpus
    )

    history, history_source, history_path, profile_summary = load_startup_history(
        config, history_jsonl=args.history_jsonl,
        profile_dataset_jsonl=args.profile_dataset_jsonl, profile_output_jsonl=args.profile_output_jsonl,
        profile_summary_json=args.profile_summary_json, profile_sample_size=args.profile_sample_size,
        profile_strategy=args.profile_strategy, profile_seed=args.profile_seed,
        profile_samples_per_prompt=args.profile_samples_per_prompt,
        allow_synthetic_fallback=args.allow_synthetic_fallback, synthetic_requests=args.synthetic_requests,
        synthetic_input_len=args.synthetic_input_len, synthetic_output_len=args.synthetic_output_len)
    result = PreflightPlanner(config, apply_best_candidate=True).run(history, allocation_hosts=hosts)
    if not result.applied or result.applied_plan is None:
        raise RuntimeError("Initial GRP did not produce a feasible resource plan")
    planned, placement = materialize_planned_cluster(result.planned_config, hosts, args.gpus_per_host)
    train_hosts, rollout_hosts = placement["train_hosts"], placement["rollout_hosts"]
    planned.to_yaml(args.output_config)

    payload = {
        **placement,
        "history_source": history_source,
        "history_jsonl": history_path,
        "profile_summary": profile_summary,
        "decision": result.to_dict(),
    }
    placement_path = Path(args.placement_json)
    placement_path.parent.mkdir(parents=True, exist_ok=True)
    placement_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        "[InitialGRPPlacement] "
        f"train_gpus={planned.train_gpus} train_hosts={','.join(train_hosts)} "
        f"rollout_gpus={planned.rollout_gpus} "
        f"rollout_hosts={','.join(rollout_hosts)} "
        f"history_source={history_source}"
    )


if __name__ == "__main__":
    main()
