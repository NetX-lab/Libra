#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTHON_BIN="${PYTHON_BIN:-python}"
if [[ "${MONZA_FULL_PYTEST:-0}" == "1" ]]; then
  TEST_TARGETS=(tests/)
else
  TEST_TARGETS=(
    tests/test_config_parsing.py
    tests/test_cmlfq_scheduler.py
    tests/test_cmlfq_cost_scheduler.py
    tests/test_cost_model_units.py
    tests/test_grp_paper_algorithms.py
    tests/test_finite_rollout_cost.py
    tests/test_preflight_planner.py
    tests/test_elastic_hybrid_pool.py
    tests/test_tier1_replay.py
    tests/test_tier2_closed_loop.py
  )
fi
mkdir -p reports
CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "$PYTHON_BIN" -m pytest -q --strict-markers -o cache_dir=/tmp/monza_pytest_cache --junitxml=reports/cpu-tests.xml "${TEST_TARGETS[@]}"
