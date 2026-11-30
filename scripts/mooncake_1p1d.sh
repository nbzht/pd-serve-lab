#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo 'Usage: bash scripts/mooncake_1p1d.sh VLLM_SOURCE MODEL NEW_OUTPUT_DIR PREFILL_GPU DECODE_GPU' >&2
  exit 2
fi

exec bash "$(dirname -- "${BASH_SOURCE[0]}")/mooncake_smoke.sh" "$@"
