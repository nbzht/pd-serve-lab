#!/usr/bin/env bash
# Keep a single-host vLLM/Mooncake pool and the gateway running until stopped.
set -euo pipefail
if [[ $# -ne 4 && $# -ne 5 ]]; then
  echo 'Usage: bash scripts/serve_local.sh MODEL NEW_RUN_DIR PREFILL_GPU [PREFILL_GPU] DECODE_GPU' >&2
  exit 2
fi
[[ $(uname -s) == Linux ]] || { echo 'This launcher requires Linux.' >&2; exit 2; }
MODEL=$1
OUT=$2
shift 2
gpus=("$@")
PYTHON=${PD_PYTHON:-python}
BASE=${PDSERVE_PORT:-8000}
CONTEXT=${PDSERVE_MAX_MODEL_LEN:-4096}
OUTPUT=${PDSERVE_MAX_OUTPUT_TOKENS:-256}
BUDGET=${PDSERVE_GPU_MEMORY_UTILIZATION:-0.60}
NAME=${PDSERVE_MODEL_NAME:-$MODEL}
START_TIMEOUT=${PDSERVE_START_TIMEOUT:-600}
if [[ ${PDSERVE_DYNAMIC_WORKERS:-0} == 1 && -z ${PDSERVE_ADMIN_KEY:-} ]]; then
  echo 'Set PDSERVE_ADMIN_KEY to manage dynamic workers.' >&2
  exit 2
fi
# Validate the queue configuration before starting GPU processes.
"$PYTHON" - <<'PY'
import os
from pdserve.gateway.config import GatewayConfig
fields = ('max_inflight', 'max_pending', 'max_queue_wait_ms', 'prefix_wait_ms', 'prefix_wait_min_tokens', 'max_decode_waiting')
limits = {field: int(os.environ['PDSERVE_' + field.upper()])
          for field in fields if 'PDSERVE_' + field.upper() in os.environ}
GatewayConfig.model_validate(dict(model='validation', prefills=[dict(id='p', url='http://p', bootstrap='http://b')],
                                 decodes=[dict(id='d', url='http://d')], **limits))
PY
[[ "$START_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid startup timeout.' >&2; exit 2; }
for gpu in "${gpus[@]}"; do
  [[ "$gpu" =~ ^([0-9]+|GPU-[0-9A-Fa-f-]+)$ ]] || { echo 'Invalid GPU selector.' >&2; exit 2; }
done

"$PYTHON" - "$BASE" "$CONTEXT" "$OUTPUT" "$BUDGET" "${gpus[@]}" <<'PY'
from contextlib import ExitStack
from importlib.metadata import version
import socket
import subprocess
import sys
from mooncake import engine

base, context, output = map(int, sys.argv[1:4])
budget = float(sys.argv[4])
assert 1024 <= base <= 65520 and context > output > 0 and 0 < budget <= 1, 'invalid launch limits'
assert version('vllm').split('+')[0] == '0.27.1', 'launcher requires vLLM 0.27.1'
assert hasattr(engine, 'TransferEngine'), 'Mooncake TransferEngine unavailable'
active = set(subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid',
                                     '--format=csv,noheader'], text=True).splitlines())
seen = set()
for device in sys.argv[5:]:
    data = subprocess.check_output(['nvidia-smi', '-i', device, '--query-gpu=uuid,memory.used',
                                    '--format=csv,noheader,nounits'], text=True).strip().split(',')
    uuid, used = [part.strip() for part in data]
    assert uuid not in seen and uuid not in active and int(used) < 256, 'select distinct idle GPUs'
    seen.add(uuid)
with ExitStack() as stack:
    for port in range(base, base + 4 + len(seen)):
        sock = stack.enter_context(socket.socket())
        sock.bind(('127.0.0.1', port))
PY

mkdir -- "$OUT"
OUT=$(cd -- "$OUT" && pwd)
mkdir -- "$OUT/kv"
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  local deadline=$((SECONDS+20)) running
  while (( SECONDS < deadline )); do
    running=0
    for pid in "${pids[@]}"; do
      if kill -0 -- "-$pid" 2>/dev/null; then running=1; fi
    done
    (( running )) || break
    sleep 1
  done
  for pid in "${pids[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
export PYTHONHASHSEED=0 VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0 VLLM_HOST_IP=127.0.0.1
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
common=(serve "$MODEL" --served-model-name "$NAME" --host 127.0.0.1 --enforce-eager
        --block-size 16 --max-model-len "$CONTEXT" --max-num-seqs 16
        --gpu-memory-utilization "$BUDGET" --enable-prefix-caching
        --prefix-caching-hash-algo sha256 --enable-prompt-tokens-details)
producer='{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_protocol":"tcp"}}'
consumer=${producer/kv_producer/kv_consumer}
count=$((${#gpus[@]}-1))
for ((i=0; i<count; i++)); do
  events=$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"ipc://%s/kv/p%s-pub","replay_endpoint":"ipc://%s/kv/p%s-replay","topic":"pd-kv"}' "$OUT" "$i" "$OUT" "$i")
  setsid env CUDA_VISIBLE_DEVICES="${gpus[i]}" VLLM_MOONCAKE_BOOTSTRAP_PORT="$((BASE+4+i))" \
    "$PYTHON" -m vllm.entrypoints.cli.main "${common[@]}" --port "$((BASE+1+i))" \
    --kv-transfer-config "$producer" --kv-events-config "$events" > "$OUT/p$i.log" 2>&1 &
  pids+=("$!")
done
setsid env CUDA_VISIBLE_DEVICES="${gpus[-1]}" "$PYTHON" -m vllm.entrypoints.cli.main \
  "${common[@]}" --port "$((BASE+3))" --kv-transfer-config "$consumer" > "$OUT/d0.log" 2>&1 &
pids+=("$!")

"$PYTHON" - "$OUT" "$NAME" "$BASE" "$CONTEXT" "$OUTPUT" "$count" <<'PY'
import json, os, sys
from pathlib import Path
out, model, base, context, output, count = sys.argv[1:]
base, context, output, count = map(int, (base, context, output, count))
config = {'model': model, 'vllm_release': '0.27.1', 'port': base,
          'max_prompt_tokens': context - output, 'max_output_tokens': output,
          'prefills': [{'id': f'p{i}', 'url': f'http://127.0.0.1:{base+1+i}',
                       'bootstrap': f'http://127.0.0.1:{base+4+i}',
                       'kv_replay': f'ipc://{out}/kv/p{i}-replay'} for i in range(count)],
          'decodes': [{'id': 'd0', 'url': f'http://127.0.0.1:{base+3}'}]}
for field, variable in [('api_key_env', 'PDSERVE_API_KEY'), ('admin_api_key_env', 'PDSERVE_ADMIN_KEY')]:
    if variable in os.environ:
        config[field] = variable
for field in ('max_inflight', 'max_pending', 'max_queue_wait_ms', 'prefix_wait_ms', 'prefix_wait_min_tokens', 'max_decode_waiting'):
    variable = 'PDSERVE_' + field.upper()
    if variable in os.environ:
        config[field] = int(os.environ[variable])
if os.environ.get('PDSERVE_DYNAMIC_WORKERS') == '1':
    topology = {role: config.pop(role) for role in ('prefills', 'decodes')}
    Path(out, 'workers.json').write_text(json.dumps(topology, indent=2))
    config['topology_file'] = 'workers.json'
Path(out, 'gateway.json').write_text(json.dumps(config, indent=2))
PY
setsid "$PYTHON" -m pdserve serve --config "$OUT/gateway.json" > "$OUT/gateway.log" 2>&1 &
pids+=("$!")
printf '%s\n' "${pids[@]}" > "$OUT/process-groups.txt"
deadline=$((SECONDS+START_TIMEOUT))
ready=0
while :; do
  for pid in "${pids[@]}"; do
    kill -0 "$pid" 2>/dev/null || { echo "A service exited. See $OUT/*.log" >&2; exit 1; }
  done
  if (( ! ready )); then
    if curl -fs --max-time 2 -o /dev/null "http://127.0.0.1:$BASE/readyz"; then
      ready=1
      printf 'Serving %s at http://127.0.0.1:%s/v1 (%sP1D). Logs: %s\n' "$NAME" "$BASE" "$count" "$OUT"
    elif (( SECONDS >= deadline )); then
      echo "Startup timed out. See $OUT/*.log" >&2
      exit 1
    fi
  fi
  sleep 1
done
