# Live vLLM KV routing with Mooncake 1P1D

The smoke uses two vLLM workers and the upstream Mooncake proxy. A replay client feeds actual prefill cache events into `PlacementRouter`. The smoke checks whether a repeated prefix becomes eligible for reuse, then confirms the proxy's responses and the connector's transfer counters. The placement decision authorizes dispatch to the only configured prefiller in this 1P1D topology; the upstream proxy executes the handoff.

## Run on one Linux host

Use two allocated CUDA GPUs and the same Python environment for vLLM and the smoke. The example targets vLLM v0.34.0 and the Mooncake Transfer Engine wheel built for its CUDA major. Select the matching wheel for your build and use a small public text model or a model already present on the host. [vLLM Mooncake instructions](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/features/mooncake_connector_usage.md)

```sh
git clone --depth 1 --branch v0.34.0 https://github.com/vllm-project/vllm.git /tmp/vllm-0.34.0
mkdir -p runs
PD_PYTHON=/path/to/vllm-env/bin/python bash scripts/mooncake_1p1d.sh \
  /tmp/vllm-0.34.0 Qwen/Qwen2.5-0.5B-Instruct runs/mooncake-smoke 0 1
```

The launcher uses one producer, one consumer and one proxy. It defaults to TCP for the connector and local IPC for KV events. `PD_MOONCAKE_PROTOCOL=rdma` uses an RDMA-capable host; set `VLLM_HOST_IP` to the appropriate reachable interface for that configuration. `PD_PORT_BASE` selects the first of four adjacent ports and defaults to 18500. `PD_GPU_MEMORY_UTILIZATION` controls the per-worker GPU memory budget and defaults to `0.60`. The output directory must be new. The launcher writes worker and proxy logs, runtime and GPU information, and `evidence.json` on success. It stops the three processes it started.

The smoke expects two successful completions, at least two resident GPU blocks for the repeated prefix, increases in both Mooncake bytes and transfer-count metrics, and no increase in transfer or receive failures. Use an isolated pair so concurrent traffic cannot produce the metric delta. The evidence records routing inputs and connector counters. The load value in this isolated smoke is fixed at zero. These checks establish connectivity and cache reuse in the tested topology; the benchmark harness measures performance separately.

Use the [2P1D comparison](mooncake-2p1d.md) to exercise selection between two live prefills and check which worker receives each request.

## Against an existing pair

Start the upstream proxy with exactly one prefiller and decoder. Configure the prefiller's `--kv-events-config` with `enable_kv_cache_events`, a `zmq` publisher, `replay_endpoint` and `topic`. Use a single full-attention KV group at data-parallel rank 0, with prefix caching enabled, SHA-256 block hashing and byte-format hashes. Run with the same vLLM version and a cold test prefix.

```sh
python -m pdserve.mooncake_smoke \
  --proxy http://127.0.0.1:18502 --prefill http://127.0.0.1:18500 \
  --decode http://127.0.0.1:18501 --kv-replay ipc:///tmp/pd-kv-replay.sock \
  --topic pd-kv --block-tokens 16 --model Qwen/Qwen2.5-0.5B-Instruct \
  --output evidence.json
```

## Replay and recovery

`VllmKvFeed` uses vLLM's replay socket to read MessagePack batches from sequence zero. Subsequent polls include the last applied frame as an anchor. `BlockStored`, `BlockRemoved` and `AllBlocksCleared` update the local GPU inventory. A gap, a changed anchor or a replay timeout makes the router mark the worker unavailable. An intact replay can restore eligibility after a temporary failure. A restarted publisher needs a new feed epoch and a replay from sequence zero. Keep the replay buffer large enough for the time between polls. [Pinned event protocol](https://github.com/vllm-project/vllm/blob/v0.34.0/vllm/distributed/kv_events.py)

The GPU hash IDs come from vLLM's prompt-block hashing, including its parent chain. Feed payloads contain cache hashes and token IDs; use local IPC or controlled publisher endpoints. The router exposes the same decision format for both this bridge and synthetic placement replay. [Placement contract](placement.md)
