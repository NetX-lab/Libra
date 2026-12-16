#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q --strict-markers --junitxml=reports/cpu-tests.xml tests/
