#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
exec python3 "$ROOT/repro/tier2_single_node_e2e/launch_e2e.py" --mode 8gpu "$@"
