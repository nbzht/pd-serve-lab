#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 5 && $# -ne 6 ]]; then
  echo 'Usage: bash scripts/mooncake_smoke.sh VLLM_SOURCE MODEL NEW_OUTPUT_DIR PREFILL_GPU [PREFILL_GPU] DECODE_GPU' >&2
  exit 2
fi

VLLM_SOURCE=$1
MODEL=$2
OUT=$3
shift 3
gpus=("$@")
DECODE_GPU=${gpus[-1]}
prefill_gpus=("${gpus[@]:0:${#gpus[@]}-1}")
PREFILL_COUNT=${#prefill_gpus[@]}
PYTHON=${PD_PYTHON:-python}
BASE=${PD_PORT_BASE:-18500}
START_TIMEOUT=${PD_START_TIMEOUT:-300}
PROTOCOL=${PD_MOONCAKE_PROTOCOL:-tcp}
GPU_UTILIZATION=${PD_GPU_MEMORY_UTILIZATION:-0.60}
RELEASE=${PD_VLLM_RELEASE:-0.34.0}
ENTRYPOINT=${PD_ENTRYPOINT:-proxy}
[[ "$ENTRYPOINT" == proxy || "$ENTRYPOINT" == gateway ]] || { echo 'Invalid PD_ENTRYPOINT'; exit 2; }
case "$RELEASE" in
  0.34.0)
    PIN=62d4bc3c7e33b1b6c906e233e6af2d3506c482ca
    PROXY_SHA=ed6d75b20026fd8714748e6bd3803b1ddaf3857f76ab6f397dbce52582d2e16f
    ;;
  0.27.1)
    [[ "$PREFILL_COUNT" -eq 2 || "$ENTRYPOINT" == gateway ]] || { echo 'Use vLLM v0.34.0 for the 1P1D transfer-byte smoke.' >&2; exit 2; }
    PIN=6e448d0ea9bf3d88d898b65449ca6dc2aec170ac
    PROXY_SHA=f8dd08a4548c2b32464e5dab67aa2a5d8925f5e9caed6403c83e888f509fdd51
    export PYTHONHASHSEED=${PYTHONHASHSEED:-0}
    [[ "$PYTHONHASHSEED" =~ ^[0-9]+$ ]] || { echo 'Use a fixed numeric PYTHONHASHSEED.' >&2; exit 2; }
    ;;
  *) echo 'Use vLLM v0.34.0 or v0.27.1.' >&2; exit 2 ;;
esac

[[ $(uname -s) == Linux ]] || { echo 'The Mooncake launcher requires Linux.' >&2; exit 2; }
PORT_COUNT=$((3*PREFILL_COUNT+1))
[[ "$BASE" =~ ^[1-9][0-9]{0,4}$ && "$BASE" -ge 1024 && "$BASE" -le $((65536-PORT_COUNT)) ]] || {
  echo 'Invalid PD_PORT_BASE.' >&2; exit 2;
}
[[ "$START_TIMEOUT" =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid PD_START_TIMEOUT.' >&2; exit 2; }
[[ "$PROTOCOL" == tcp || "$PROTOCOL" == rdma ]] || { echo 'Use tcp or rdma.' >&2; exit 2; }
PROXY_SCRIPT="$VLLM_SOURCE/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py"
devices=$(IFS=,; printf '%s' "${gpus[*]}")
for gpu in "${gpus[@]}"; do
  [[ "$gpu" =~ ^([0-9]+|GPU-[0-9A-Fa-f-]+)$ ]] || { echo "Invalid GPU selector: $gpu" >&2; exit 2; }
done
assigned=$(nvidia-smi -i "$devices" --query-gpu=uuid --format=csv,noheader)
[[ $(printf '%s\n' "$assigned" | sort -u | wc -l) -eq ${#gpus[@]} ]] || {
  echo 'Select a different physical GPU for each worker.' >&2; exit 2;
}
runtime=$("$PYTHON" - "$BASE" "$PORT_COUNT" "$GPU_UTILIZATION" "$RELEASE" "$PROXY_SCRIPT" "$PROXY_SHA" "$ENTRYPOINT" <<'PY'
from contextlib import ExitStack
from hashlib import sha256
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import socket
import sys

from mooncake import engine

base, count, budget, release, proxy, expected, entrypoint = sys.argv[1:]
if entrypoint == "proxy" and sha256(Path(proxy).read_bytes()).hexdigest() != expected:
    raise SystemExit(f"Use the unmodified Mooncake proxy from vLLM v{release}.")
if version("vllm").split("+", 1)[0] != release:
    raise SystemExit(f"Use vLLM v{release}.")
if not hasattr(engine, "TransferEngine"):
    raise SystemExit("Mooncake TransferEngine is unavailable.")
if not 0 < float(budget) <= 1:
    raise SystemExit("PD_GPU_MEMORY_UTILIZATION must be greater than 0 and at most 1.")
with ExitStack() as stack:
    for port in range(int(base), int(base) + int(count)):
        server = stack.enter_context(socket.socket())
        server.bind(("127.0.0.1", port))
for package in ("vllm", "mooncake-transfer-engine", "mooncake-transfer-engine-cuda13"):
    try:
        print(f"{package}={version(package)}")
    except PackageNotFoundError:
        pass
print(f"mooncake_engine={engine.__file__}")
PY
)

DECODE=$((BASE+1))
mkdir -- "$OUT"
nvidia-smi -i "$devices" --query-gpu=index,name,driver_version,memory.total,memory.used --format=csv > "$OUT/gpus.csv"
printf '%s\n' "$runtime" > "$OUT/runtime.txt"
printf '%s\n' "vllm_source=$PIN" "proxy_sha256=$PROXY_SHA" "model=$MODEL" "protocol=$PROTOCOL" \
  "topology=${PREFILL_COUNT}P1D" "gpu_memory_utilization=$GPU_UTILIZATION" > "$OUT/config.txt"

IPC_DIR=$(mktemp -d /tmp/pdserve-kv.XXXXXXXX)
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
  rm -f -- "$IPC_DIR"/p{0,1}-{pub,replay}.sock
  rmdir -- "$IPC_DIR" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

export VLLM_HOST_IP=${VLLM_HOST_IP:-127.0.0.1}
export VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0
export PYTHONHASHSEED=${PYTHONHASHSEED:-0}
common=(serve "$MODEL" --host 127.0.0.1 --enforce-eager --block-size 16 --max-model-len 512
        --gpu-memory-utilization "$GPU_UTILIZATION" --enable-prefix-caching --prefix-caching-hash-algo sha256)
producer=$(printf '{"kv_connector":"MooncakeConnector","kv_role":"kv_producer","kv_connector_extra_config":{"mooncake_protocol":"%s"}}' "$PROTOCOL")
consumer=${producer/kv_producer/kv_consumer}
prefill_ports=("$BASE" "$((BASE+4))")
proxy_ports=("$((BASE+2))" "$((BASE+5))")
bootstrap_ports=("$((BASE+3))" "$((BASE+6))")
prefill_logs=(prefill)
proxy_logs=(proxy)
if [[ "$PREFILL_COUNT" -eq 2 ]]; then
  prefill_logs=(prefill-p0 prefill-p1)
  proxy_logs=(proxy-p0 proxy-p1)
fi
for i in "${!prefill_gpus[@]}"; do
  events=$(printf '{"enable_kv_cache_events":true,"publisher":"zmq","endpoint":"ipc://%s/p%s-pub.sock","replay_endpoint":"ipc://%s/p%s-replay.sock","topic":"pd-kv"}' "$IPC_DIR" "$i" "$IPC_DIR" "$i")
  setsid env CUDA_VISIBLE_DEVICES="${prefill_gpus[i]}" VLLM_MOONCAKE_BOOTSTRAP_PORT="${bootstrap_ports[i]}" \
    "$PYTHON" -m vllm.entrypoints.cli.main "${common[@]}" --port "${prefill_ports[i]}" \
    --kv-transfer-config "$producer" --kv-events-config "$events" > "$OUT/${prefill_logs[i]}.log" 2>&1 &
  pids+=("$!")
done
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

for i in "${!prefill_gpus[@]}"; do
  wait_ready "${prefill_logs[i]}" curl -fs --max-time 2 -o /dev/null "http://127.0.0.1:${prefill_ports[i]}/health"
done
wait_ready decode curl -fs --max-time 2 -o /dev/null "http://127.0.0.1:$DECODE/health"
if [[ "$ENTRYPOINT" == gateway ]]; then
  export PD_SMOKE_API_KEY PD_SMOKE_ADMIN_KEY
  PD_SMOKE_API_KEY=$("$PYTHON" -c 'import secrets; print(secrets.token_hex(24))')
  PD_SMOKE_ADMIN_KEY=$("$PYTHON" -c 'import secrets; print(secrets.token_hex(24))')
  "$PYTHON" - "$MODEL" "$RELEASE" "$BASE" "$PREFILL_COUNT" "$IPC_DIR" "$OUT/gateway.json" <<'PY'
import json, os, sys
model, release, base, count, ipc, output = sys.argv[1:]
base, count = int(base), int(count)
config = {"model": model, "vllm_release": release, "port": base + 2,
          "hash_seed": os.environ["PYTHONHASHSEED"], "max_inflight": 4,
          "max_prompt_tokens": 256, "max_output_tokens": 64,
          "api_key_env": "PD_SMOKE_API_KEY", "admin_api_key_env": "PD_SMOKE_ADMIN_KEY",
          "prefills": [{"id": f"p{i}", "url": f"http://127.0.0.1:{base + i * 4}",
                        "bootstrap": f"http://127.0.0.1:{base + i * 3 + 3}",
                        "kv_replay": f"ipc://{ipc}/p{i}-replay.sock"} for i in range(count)],
          "decodes": [{"id": "d0", "url": f"http://127.0.0.1:{base + 1}"}]}
with open(output, "x") as f:
    json.dump(config, f, indent=2)
PY
  setsid "$PYTHON" -m pdserve serve --config "$OUT/gateway.json" > "$OUT/gateway.log" 2>&1 &
  pids+=("$!")
  wait_ready gateway curl -fs --max-time 2 -o /dev/null "http://127.0.0.1:$((BASE+2))/readyz"
  "$PYTHON" -m pdserve.gateway_probe --config "$OUT/gateway.json" --output "$OUT/evidence.json"
  exit
fi
for i in "${!prefill_gpus[@]}"; do
  setsid "$PYTHON" -u "$PROXY_SCRIPT" \
    --host 127.0.0.1 --port "${proxy_ports[i]}" --prefill "http://127.0.0.1:${prefill_ports[i]}" "${bootstrap_ports[i]}" \
    --decode "http://127.0.0.1:$DECODE" > "$OUT/${proxy_logs[i]}.log" 2>&1 &
  pids+=("$!")
done
for i in "${!prefill_gpus[@]}"; do
  wait_ready "${proxy_logs[i]}" grep -Fq 'All prefiller instances are ready.' "$OUT/${proxy_logs[i]}.log"
  wait_ready "${proxy_logs[i]} listener" curl -s --max-time 2 -o /dev/null "http://127.0.0.1:${proxy_ports[i]}/"
done

if [[ "$PREFILL_COUNT" -eq 1 ]]; then
  "$PYTHON" -m pdserve.mooncake_smoke --proxy "http://127.0.0.1:${proxy_ports[0]}" \
    --prefill "http://127.0.0.1:${prefill_ports[0]}" --decode "http://127.0.0.1:$DECODE" \
    --kv-replay "ipc://$IPC_DIR/p0-replay.sock" --model "$MODEL" --output "$OUT/evidence.json"
else
  "$PYTHON" -m pdserve.mooncake_routing --vllm-release "$RELEASE" --model "$MODEL" \
    --prefiller "http://127.0.0.1:${prefill_ports[0]}" "ipc://$IPC_DIR/p0-replay.sock" "http://127.0.0.1:${proxy_ports[0]}" \
    --prefiller "http://127.0.0.1:${prefill_ports[1]}" "ipc://$IPC_DIR/p1-replay.sock" "http://127.0.0.1:${proxy_ports[1]}" \
    --decode "http://127.0.0.1:$DECODE" --output "$OUT/evidence.json"
fi
