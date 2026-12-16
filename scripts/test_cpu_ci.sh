#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
CUDA_VISIBLE_DEVICES="" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q --strict-markers -o cache_dir=/tmp/monza_pytest_cache --junitxml=reports/cpu-tests.xml tests/
