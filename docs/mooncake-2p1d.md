# Compare routes on a live Mooncake 2P1D deployment

This probe uses two prefill workers, one decoder, and one fixed upstream Mooncake proxy per prefiller. Each proxy targets the same decoder and a single prefiller. The probe reads KV replay from both prefills and sends the request to the proxy for the worker selected by `PlacementRouter`. vLLM and Mooncake own generation and the KV handoff.

## Reproduce

Use an isolated Linux host with three allocated CUDA GPUs. Install vLLM and the Mooncake Transfer Engine wheel for the CUDA major of your vLLM build. Run the launcher from the repository root. The example uses a small seeded Llama checkpoint generated locally in the vLLM environment.

```sh
export PD_PYTHON=/path/to/vllm-env/bin/python
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git /tmp/vllm-0.34.0
mkdir -p runs
"$PD_PYTHON" scripts/mooncake_fixture.py runs/tiny-llama
PD_GPU_MEMORY_UTILIZATION=0.12 bash scripts/mooncake_smoke.sh \
  /tmp/vllm-0.34.0 runs/tiny-llama runs/routing-2p1d 0 1 2
```

The launcher assigns the GPUs to `p0`, `p1`, and decode in that order. It uses seven consecutive ports from `PD_PORT_BASE` (default `18500`), local IPC for KV events, and TCP for Mooncake by default. It writes worker logs, the runtime, GPU metadata, and `evidence.json` to a new output directory. It shuts down the processes it started. For the recorded CUDA 12.9 setup, use a vLLM v0.27.1 checkout and set `PD_VLLM_RELEASE=0.27.1` with the CUDA 12 Mooncake wheel. The older release also needs the same numeric `PYTHONHASHSEED` for each worker and the probe. The launcher defaults it to `0`. [Upstream vLLM Mooncake setup](https://docs.vllm.ai/en/v0.34.0/features/mooncake_connector_usage/)

On an existing deployment, configure byte-format SHA-256 block hashes, the same block size and model on each worker, and a separate ZMQ replay endpoint on each prefiller. Use one full-attention KV group at data-parallel rank 0. Pass each worker's HTTP, replay, and fixed-proxy endpoints together.

```sh
python -m pdserve.mooncake_routing --model MODEL --decode http://127.0.0.1:18501 \
  --prefiller http://127.0.0.1:18500 ipc:///tmp/p0-replay.sock http://127.0.0.1:18502 \
  --prefiller http://127.0.0.1:18504 ipc:///tmp/p1-replay.sock http://127.0.0.1:18505 \
  --output evidence.json
```

## What passes

Both trials use the same request shape and separate token sequences to avoid carrying over the first trial's prefix. Each starts at zero reuse on both prefills, warms three full blocks on `p1`, and waits for those blocks to appear in replay. The two workers have zero queued work in this isolated serial probe.

| Policy | Selected prefiller | Live prefill prefix hits at block size 16 |
| --- | --- | ---: |
| `load-only` | `p0` wins the tie by worker ID | 0 tokens |
| `kv-aware` | `p1` has the lower estimated prefill cost | 48 tokens |

Each measured request must return a completion, advance the selected worker's prefix-cache query counter, leave the other worker's counter unchanged, and advance the decoder's external prefix-hit counter. The check also verifies priming traffic before taking the measured counter baseline. Missing or reset counters, unexpected traffic, an unavailable publisher, and the wrong cache residency fail the experiment.

The cost fields in the decision are router estimates. The run checks dispatch and KV reuse. Concurrent load, TTFT and transfer bytes require separate measurements. See the [recorded run](results/mooncake-2p1d-a100.md) and the [1P1D transfer-byte smoke](mooncake-1p1d.md).
