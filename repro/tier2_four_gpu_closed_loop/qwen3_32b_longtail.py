"""Dataset builder, cost profiles, and seeded causal trees for Tier-2 Mode 1/2
native `Qwen3-32B` long-tail closed-loop RL evaluation (`gpu_memory_utilization=0.80`,
`max_model_len=40960 / 32768`, `max_num_seqs=48`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from RL_Framework.infra.scheduling.cmlfq_prefix_tree import CausalPrefixTree, Trajectory
from RL_Framework.infra.scheduling.cmlfq_tool_state import (
    ExecutionStatus,
    PayloadSizeClass,
    ToolReturnState,
)

MATH_QUESTIONS: tuple[tuple[str, str], ...] = (
    ("Find the remainder when $7^{2025} + 11^{2025}$ is divided by $1000$.", "18"),
    (
        "Find the smallest positive integer $n$ such that $n \\equiv 3 \\pmod{7}$, "
        "$n \\equiv 5 \\pmod{11}$, and $n \\equiv 9 \\pmod{13}$.",
        "269",
    ),
    (
        "How many ordered triples of positive integers $(a, b, c)$ satisfy "
        "$a + b + c = 30$ with $a \\le 12$, $b \\le 14$, and $c \\le 16$?",
        "90",
    ),
    (
        "How many lattice paths from $(0,0)$ to $(6,6)$ taking steps $(+1,0)$ or "
        "$(0,+1)$ avoid both $(2,3)$ and $(4,4)$?",
        "334",
    ),
    (
        "Let $r_1, r_2, r_3$ be the roots of $x^3 - 7x^2 + 11x - 3 = 0$. "
        "Compute $r_1^3 + r_2^3 + r_3^3$.",
        "121",
    ),
    (
        "A sequence satisfies $a_0 = 1$, $a_1 = 3$, and $a_n = 5a_{n-1} - 6a_{n-2} + n$ "
        "for $n \\ge 2$. Find $a_{10} \\bmod 1000$.",
        "795",
    ),
    (
        "How many triples of non-negative integers $(x, y, z)$ satisfy $3x + 5y + 7z = 100$?",
        "55",
    ),
    (
        "Triangle $ABC$ has sides $AB = 13, AC = 14, BC = 15$. Angle bisector $AD$ "
        "meets $BC$ at $D$. Area($\\triangle ABD$) $= p/q$ irreducible; find $p+q$.",
        "373",
    ),
    (
        "In a circle of radius $13$, chord $AB$ has length $24$ with midpoint $M$. "
        "$P$ is on $AB$ at distance $4$ from $M$; chord $CD \\perp AB$ at $P$. Compute $CD^2$.",
        "612",
    ),
    (
        "Find the remainder when $\\binom{30}{15} + \\binom{30}{10}$ is divided by $1009$.",
        "945",
    ),
    (
        "How many $5$-digit integers (from $10000$ to $99999$) have digit sum $23$ "
        "and every digit at most $6$?",
        "321",
    ),
    (
        "Three distinct integers are chosen at random from $\\{1,\\dots,20\\}$. "
        "Probability their product is divisible by $4$ is $p/q$; find $p+q$.",
        "129",
    ),
    (
        "Over all permutations $(a,b,c,d,e)$ of $\\{2,5,9,14,20\\}$, find the maximum "
        "value of $ab+bc+cd+de$.",
        "548",
    ),
    (
        "How many functions $f:\\{1,2,3,4,5\\}\\to\\{1,2,3,4,5\\}$ satisfy "
        "$f(f(f(x)))=x$ for all $x$?",
        "21",
    ),
    (
        "Let $F_1=1, F_2=1, F_n=F_{n-1}+F_{n-2}$. Compute $\\sum_{k=1}^{15} F_k^2$.",
        "602070",
    ),
    (
        "Find the number of positive divisors of $2^5 \\cdot 3^4 \\cdot 5^3$ that "
        "are strictly less than $1000$.",
        "68",
    ),
)

# 16-problem repeating archetype cycle:
#   31.25% long (>15k-22k tokens: 18.75% long_unambig + 12.5% bimodal long_cascading),
#   18.75% medium (~5.1k-5.6k tokens),
#   50.00% short (37.5% short_bimodal + 6.25% short_recover + 6.25% short_clean).
CYCLE_16: tuple[str, ...] = (
    "long_unambig",
    "short_bimodal",
    "long_cascading",
    "short_bimodal",
    "medium",
    "short_bimodal",
    "long_unambig",
    "short_recover",
    "medium",
    "short_bimodal",
    "long_cascading",
    "short_bimodal",
    "long_unambig",
    "short_clean",
    "medium",
    "short_bimodal",
)


def build_qwen3_32b_dataset_rows(
    num_prompts: int,
    *,
    tier_mode: str = "3tier",
) -> list[dict[str, Any]]:
    """Build deterministic multi-turn long-tail DAPO-Math rows for Qwen3-32B."""
    if tier_mode not in ("3tier", "2tier"):
        raise ValueError(f"Unsupported tier_mode {tier_mode!r}; expected '3tier' or '2tier'")

    rows: list[dict[str, Any]] = []
    for idx in range(num_prompts):
        q_base, ans = MATH_QUESTIONS[idx % len(MATH_QUESTIONS)]
        arch = CYCLE_16[idx % len(CYCLE_16)]
        is_peak = (idx // len(CYCLE_16)) % 2 == 1
        question = f"[Problem #{idx + 1}] {q_base}"

        if arch == "short_clean":
            row: dict[str, Any] = {
                "prompt_id": f"dapo_q3_32b_{tier_mode}_{idx:03d}",
                "question": question + " Put the final answer in \\boxed{} concisely. /no_think",
                "ground_truth": ans,
                "answer": ans,
                "data_source": "dapo_math_qwen3_32b_longtail",
                "archetype": "short_clean",
                "max_turns": 1,
                "turn_max_tokens": [320],
                "rollout1_max_turns": 1,
                "rollout1_turn_max_tokens": [280],
                "ignore_eos": True,
                "payload_size_class": [],
                "rollout1_payload_size_class": [],
                "validator_hint": "",
                "tool_status": "",
                "rollout1_tool_status": "",
            }
        elif arch == "short_recover":
            row = {
                "prompt_id": f"dapo_q3_32b_{tier_mode}_{idx:03d}",
                "question": question,
                "ground_truth": ans,
                "answer": ans,
                "data_source": "dapo_math_qwen3_32b_longtail",
                "archetype": "short_recover",
                "max_turns": 2,
                "turn_max_tokens": [256, 360],
                "rollout1_max_turns": 2,
                "rollout1_turn_max_tokens": [256, 320],
                "ignore_eos": True,
                "payload_size_class": ["small"],
                "rollout1_payload_size_class": ["small"],
                "validator_hint": "Verify modular arithmetic carefully before concluding.",
                "tool_status": "timeout",
                "rollout1_tool_status": "timeout",
            }
        elif arch == "short_bimodal":
            row = {
                "prompt_id": f"dapo_q3_32b_{tier_mode}_{idx:03d}",
                "question": question + " Solve step by step and end with \\boxed{}.",
                "ground_truth": ans,
                "answer": ans,
                "data_source": "dapo_math_qwen3_32b_longtail",
                "archetype": "short_bimodal",
                "max_turns": 2,
                "turn_max_tokens": [256, 290],
                "rollout1_max_turns": 2,
                "rollout1_turn_max_tokens": [256, 270],
                "ignore_eos": True,
                "payload_size_class": ["small"],
                "rollout1_payload_size_class": ["small"],
                "validator_hint": "Minor formatting/sign check failed; fix final boxed value.",
                "tool_status": "failure",
                "rollout1_tool_status": "failure",
            }
        elif arch == "medium":
            t_med0 = [256, 5100] if tier_mode == "3tier" else [256, 5600]
            t_med1 = [256, 4900] if tier_mode == "3tier" else [256, 5400]
            row = {
                "prompt_id": f"dapo_q3_32b_{tier_mode}_{idx:03d}",
                "question": (
                    question
                    + " Derive all intermediate lemmas and modular cases explicitly before concluding."
                ),
                "ground_truth": ans,
                "answer": ans,
                "data_source": "dapo_math_qwen3_32b_longtail",
                "archetype": "medium",
                "max_turns": 2,
                "turn_max_tokens": t_med0,
                "rollout1_max_turns": 2,
                "rollout1_turn_max_tokens": t_med1,
                "ignore_eos": True,
                "payload_size_class": ["medium"],
                "rollout1_payload_size_class": ["medium"],
                "validator_hint": "Intermediate bound check failed; expand full casework derivation.",
                "tool_status": "failure",
                "rollout1_tool_status": "failure",
            }
        else:
            if tier_mode == "3tier":
                # Up to 22,056 generated tokens (~22.7k context within max_model_len=40960)
                t_r0 = [256, 4200, 8800, 8800] if is_peak else [256, 4200, 8500, 8600]
                t_r1 = [256, 4200, 8600, 8600] if is_peak else [256, 4200, 8300, 8400]
            else:
                # Up to 19,856 generated tokens (~20.5k context within max_model_len=32768)
                t_r0 = [256, 4000, 7800, 7800] if is_peak else [256, 4000, 7500, 7600]
                t_r1 = [256, 4000, 7600, 7600] if is_peak else [256, 4000, 7300, 7400]
            p_classes = (
                ["small", "large", "large"]
                if arch == "long_cascading"
                else ["large", "large", "large"]
            )
            row = {
                "prompt_id": f"dapo_q3_32b_{tier_mode}_{idx:03d}",
                "question": (
                    question
                    + " Provide an exhaustive, rigorous multi-case mathematical proof and full step-by-step verification."
                ),
                "ground_truth": ans,
                "answer": ans,
                "data_source": "dapo_math_qwen3_32b_longtail",
                "archetype": arch,
                "max_turns": 4,
                "turn_max_tokens": t_r0,
                "rollout1_max_turns": 4,
                "rollout1_turn_max_tokens": t_r1,
                "ignore_eos": True,
                "payload_size_class": p_classes,
                "rollout1_payload_size_class": p_classes,
                "validator_hint": (
                    "Proof verification failed on boundary cases; re-derive every sub-case thoroughly from first principles."
                ),
                "tool_status": "failure",
                "rollout1_tool_status": "failure",
            }
        rows.append(row)
    return rows


def write_qwen3_32b_dataset(
    dataset_path: Path,
    *,
    num_prompts: int,
    tier_mode: str = "3tier",
) -> Path:
    """Materialize JSONL dataset rows to ``dataset_path``."""
    dataset_path.parent.mkdir(parents=True, exist_ok=True)
    rows = build_qwen3_32b_dataset_rows(num_prompts, tier_mode=tier_mode)
    dataset_path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return dataset_path


def seed_qwen3_32b_tree(
    tree_path: Path,
    *,
    tier_mode: str,
    policy: str,
) -> None:
    """Seed calibrated warmup trajectories for `cmlfq` and `cmlfq_cost`.

    On 3-tier (`short<=1200`, `medium<=5800`, `long<=40960`):
      - `[small:failure]` has mean `5,585 <= 5,800` (`medium`) vs P90 `21,500 > 5,800`
        (`long`), creating a bimodal disagreement so heuristic `cmlfq` defers migration
        until Turn 1 finishes (`4,456` tokens) while `cmlfq_cost` promotes eagerly at
        Turn 0 (`256` tokens) via `residual_distribution`.
      - Turn-3 remaining (`8,650 > 5,800`) stays strictly above `medium`, avoiding
        late-turn demotion off `TP=4`.
    """
    unit = "model_generated_tokens" if policy == "cmlfq_cost" else "context_tokens"
    tree = CausalPrefixTree()

    small_fail = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeSmall, ExecutionStatus.ToolFailure
    )
    small_timeout = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeSmall, ExecutionStatus.ToolTimeout
    )
    med_fail = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeMedium, ExecutionStatus.ToolFailure
    )
    large_fail = ToolReturnState(
        "dapo_math_validator", PayloadSizeClass.SizeLarge, ExecutionStatus.ToolFailure
    )

    if tier_mode == "3tier":
        long_rem = [21500.0, 17300.0, 8650.0]
        long_tot = 21756.0
        med_rem = [5000.0]
        med_tot = 5256.0
    else:
        long_rem = [19300.0, 15300.0, 7650.0]
        long_tot = 19556.0
        med_rem = [5500.0]
        med_tot = 5756.0

    specs = [
        (12, [large_fail, large_fail, large_fail], long_rem, long_tot),
        (8, [small_fail, large_fail, large_fail], long_rem, long_tot),
        (24, [small_fail], [280.0], 536.0),
        (12, [med_fail], med_rem, med_tot),
        (4, [small_timeout], [340.0], 596.0),
    ]
    idx = 0
    for count, states, rem, tot in specs:
        for _ in range(count):
            tree.insert(
                Trajectory(
                    prompt_id=f"__warmup_q3_32b_{idx}",
                    return_states=list(states),
                    total_remaining_lengths=list(rem),
                    total_length=tot,
                    remaining_unit=unit,
                )
            )
            idx += 1

    suffix = tree_path.suffix or ".json"
    stem = (
        tree_path.name[: -len(tree_path.suffix)]
        if tree_path.suffix
        else tree_path.name
    )
    for stale in tree_path.parent.glob(f"{stem}.rank_*{suffix}"):
        stale.unlink(missing_ok=True)
    tree.save(str(tree_path))
