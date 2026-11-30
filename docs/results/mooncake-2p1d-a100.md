# Mooncake 2P1D routing on three A100 GPUs

**Run date** 2026-11-30. One Linux host with three NVIDIA A100-SXM4-80GB GPUs and driver 580.178.04. Two dedicated prefills and one decoder used Mooncake TCP inside an isolated container. The test used vLLM `0.27.1+cu129`, Mooncake Transfer Engine `0.3.14` built for CUDA 12, and the seeded two-layer Llama fixture. The per-worker GPU memory budget was `0.12`.

| Policy | Selected prefill | Prefill GPU prefix hits | Decoder external prefix hits | Prompt / generated tokens |
| --- | --- | ---: | ---: | ---: |
| Load only | `p0` | 0 | 33 | 81 / 4 |
| KV aware | `p1` | 48 | 33 | 81 / 4 |

The 49-token priming request in each trial put three 16-token blocks on `p1`. Both workers had zero queued work. The measured request advanced the query counter only on the selected prefiller. The decoder already had part of each prefix from priming, so its measured external hits cover the 33-token remainder. The local-hit and external-hit counters describe different execution stages.

The [raw evidence](mooncake-2p1d-a100.json) records the publisher sequences, candidate scores, completion usage, and per-worker counter deltas. This serial run checks routing and handoff using a locally generated model. Throughput, TTFT and transfer bytes require their own measurements.

## Reproduce

Use the [2P1D launcher](../mooncake-2p1d.md) in a vLLM `0.27.1+cu129` environment with the CUDA 12 build of `mooncake-transfer-engine==0.3.14`. The base container was `vllm/vllm-openai:v0.27.1-cu129-ubuntu2404`, digest `sha256:0e1ee52750c67718a596ba63176034aa18b439c4a69896ac5a0a8393919aa4df`. Launch with the unmodified [v0.27.1 proxy](https://github.com/vllm-project/vllm/blob/6e448d0ea9bf3d88d898b65449ca6dc2aec170ac/examples/disaggregated/mooncake_connector/mooncake_connector_proxy.py).

```sh
export PD_PYTHON=/path/to/vllm-env/bin/python
git clone --depth 1 --branch v0.27.1 https://github.com/vllm-project/vllm.git /tmp/vllm-0.27.1
mkdir -p runs
"$PD_PYTHON" scripts/mooncake_fixture.py runs/tiny-llama
PD_VLLM_RELEASE=0.27.1 PD_GPU_MEMORY_UTILIZATION=0.12 bash scripts/mooncake_smoke.sh \
  /tmp/vllm-0.27.1 runs/tiny-llama runs/a100-2p1d 0 1 2
```
