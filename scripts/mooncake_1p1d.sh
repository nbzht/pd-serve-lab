#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 ]]; then
  echo 'Usage: bash scripts/mooncake_1p1d.sh VLLM_SOURCE MODEL NEW_OUTPUT_DIR PREFILL_GPU DECODE_GPU' >&2
  exit 2
fi

VLLM_SOURCE=$1
MODEL=$2
OUT=$3
PREFILL_GPU=$4
DECODE_GPU=$5
PYTHON=${PD_PYTHON:-python}
BASE=${PD_PORT_BASE:-18500}
START_TIMEOUT=${PD_START_TIMEOUT:-300}
PROTOCOL=${PD_MOONCAKE_PROTOCOL:-tcp}
GPU_UTILIZATION=${PD_GPU_MEMORY_UTILIZATION:-0.60}
PIN=62d4bc3c7e33b1b6c906e233e6af2d3506c482ca

[[ $(uname -s) == Linux ]] || { echo 'The Mooncake launcher requires Linux.' >&2; exit 2; }
[[ "$PREFILL_GPU" != "$DECODE_GPU" ]] || { echo 'Select two different GPUs.' >&2; exit 2; }
[[ "$BASE" =~ ^[1-9][0-9]{0,4}$ && "$BASE" -ge 1024 && "$BASE" -le 65531 ]] || { echo 'Invalid PD_PORT_BASE.' >&2; exit 2; }
[[ "$START_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid PD_START_TIMEOUT.' >&2; exit 2; }
[[ "$PROTOCOL" == tcp || "$PROTOCOL" == rdma ]] || { echo 'Use tcp or rdma.' >&2; exit 2; }
[[ $(git -C "$VLLM_SOURCE" rev-parse HEAD) == "$PIN" ]] || { echo 'Use vLLM source v0.34.0.' >&2; exit 2; }
"$PYTHON" -c 'from importlib.metadata import version; from mooncake.engine import TransferEngine; import sys; sys.exit(0 if version("vllm").split("+", 1)[0] == "0.34.0" else "Use vLLM v0.34.0.")'
assigned=$(nvidia-smi -i "$PREFILL_GPU,$DECODE_GPU" --query-gpu=uuid --format=csv,noheader)
[[ $(printf '%s\n' "$assigned" | sort -u | wc -l) -eq 2 ]] || { echo 'Select two different physical GPUs.' >&2; exit 2; }
"$PYTHON" - "$BASE" "$GPU_UTILIZATION" <<'PY'
from contextlib import ExitStack
import socket
import sys

if not 0 < float(sys.argv[2]) <= 1:
    raise SystemExit("PD_GPU_MEMORY_UTILIZATION must be greater than 0 and at most 1.")
with ExitStack() as stack:
    for port in range(int(sys.argv[1]), int(sys.argv[1]) + 4):
        server = stack.enter_context(socket.socket())
        server.bind(("127.0.0.1", port))
PY

PREFILL=$BASE
DECODE=$((BASE+1))
PROXY=$((BASE+2))
BOOTSTRAP=$((BASE+3))
mkdir -- "$OUT"
nvidia-smi -i "$PREFILL_GPU,$DECODE_GPU" --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv > "$OUT/gpus.csv"
"$PYTHON" -m pip show vllm mooncake-transfer-engine mooncake-transfer-engine-cuda13 > "$OUT/runtime.txt" 2>&1 || true
printf '%s\n' "vllm_source=$PIN" "model=$MODEL" "protocol=$PROTOCOL" > "$OUT/config.txt"

IPC_DIR=$(mktemp -d /tmp/pdserve-kv.XXXXXXXX)
PUB="ipc://$IPC_DIR/pub.sock"
REPLAY="ipc://$IPC_DIR/replay.sock"
pids=()
cleanup() {
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  local until_exit=$((SECONDS+10))
  local running
  while (( SECONDS < until_exit )); do
    running=0
    for pid in "${pids[@]}"; do
      if kill -0 -- "-$pid" 2>/dev/null; then running=1; fi
    done
    (( running )) || break
    sleep 1
  done
  for pid in "${pids[@]}"; do kill -KILL -- "-$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  rm -f -- "$IPC_DIR/pub.sock" "$IPC_DIR/replay.sock"
  rmdir -- "$IPC_DIR" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export VLLM_HOST_IP=${VLLM_HOST_IP:-127.0.0.1}
export VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0
common=(serve "$MODEL" --host 127.0.0.1 --enforce-eager --block-size 16 --max-model-len 512
        --gpu-memory-utilization "$GPU_UTILIZATION" --enable-prefix-caching --prefix-caching-hash-algo sha256)
producer=$(printf '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_protocol":"%s"}}' "$PROTOCOL")
consumer=${producer/kv_producer/kv_consumer}
events=$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"%s","replay_endpoint":"%s","topic":"pd-kv"}' "$PUB" "$REPLAY")

setsid env CUDA_VISIBLE_DEVICES="$PREFILL_GPU" VLLM_MOONCAKE_BOOTSTRAP_PORT="$BOOTSTRAP" \
  "$PYTHON" -m vllm.entrypoints.cli.main "${common[@]}" --port "$PREFILL" \
  --kv-transfer-config "$producer" --kv-events-config "$events" > "$OUT/prefill.log" 2>&1 &
pids+=("$!")
setsid env CUDA_VISIBLE_DEVICES="$DECODE_GPU" \
  "$PYTHON" -m vllm.entrypoints.cli.main "${common[@]}" --port "$DECODE" \
  --kv-transfer-config "$consumer" > "$OUT/decode.log" 2>&1 &
pids+=("$!")

deadline=$((SECONDS+START_TIMEOUT))
wait_ready() {
  local label=$1
  shift
  until "$@"; do
    for pid in "${pids[@]}"; do
      kill -0 "$pid" 2>/dev/null || { echo "A process exited while waiting for $label. See $OUT." >&2; return 1; }
    done
    (( SECONDS < deadline )) || { echo "Timed out waiting for $label. See $OUT." >&2; return 1; }
    sleep 1
  done
}

wait_ready prefill curl -fs --max-time 2 -o /dev/null "http://127.0.0.1:$PREFILL/health"
wait_ready decode curl -fs --max-time 2 -o /dev/null "http://127.0.0.1:$DECODE/health"
setsid "$PYTHON" -u "$VLLM_SOURCE/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py" \
  --host 127.0.0.1 --port "$PROXY" --prefill "http://127.0.0.1:$PREFILL" "$BOOTSTRAP" \
  --decode "http://127.0.0.1:$DECODE" > "$OUT/proxy.log" 2>&1 &
pids+=("$!")
wait_ready proxy grep -Fq 'All prefiller instances are ready.' "$OUT/proxy.log"
wait_ready proxy-listener curl -s --max-time 2 -o /dev/null "http://127.0.0.1:$PROXY/"

"$PYTHON" -m pdserve.mooncake_smoke --proxy "http://127.0.0.1:$PROXY" \
  --prefill "http://127.0.0.1:$PREFILL" --decode "http://127.0.0.1:$DECODE" \
  --kv-replay "$REPLAY" --model "$MODEL" --output "$OUT/evidence.json"
