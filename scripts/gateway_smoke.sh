#!/usr/bin/env bash
# Reuse the worker lifecycle and process-group cleanup from the connector smoke.
set -euo pipefail
if [[ $# -ne 4 && $# -ne 5 ]]; then
  echo 'Usage: bash scripts/gateway_smoke.sh MODEL NEW_OUTPUT_DIR PREFILL_GPU [PREFILL_GPU] DECODE_GPU' >&2
  exit 2
fi
export PD_ENTRYPOINT=gateway PD_VLLM_RELEASE=${PD_VLLM_RELEASE:-0.27.1}
exec bash "$(dirname "$0")/mooncake_smoke.sh" - "$@"
