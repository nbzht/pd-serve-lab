# PD Serve Lab

PD Serve Lab provides a cache-aware serving gateway for disaggregated LLM inference, with an experiment toolkit for evaluating routing changes. The gateway admits client requests, selects prefill and decode workers from live load and KV events, coordinates a Mooncake handoff, and owns the request through completion or cancellation.

The current development focus is **prefill routing under hot-prefix bursts**: deciding when waiting for a cached worker is cheaper than recomputing on another worker. An optional measured cost profile accounts for each worker's uncached tokens and cached context, and feeds those estimates into burst reservations. Online adaptation and demonstrated performance improvements remain targets; the current functional smoke does not establish them.

**Status: alpha.** The independent gateway has a real A100 2P1D functional check and CPU failure-path tests. Its current scope is one model, one gateway process, single-rank vLLM workers, text chat/completion clients and GPU-resident cache affinity. Host offload, cross-host transfer scheduling, HA and production performance qualification remain open work. See [the product architecture](docs/architecture.md) and [delivery roadmap](ROADMAP.md).

## Serve requests

```sh
pip install '.[serve]'
# Set PDSERVE_API_KEY and PDSERVE_ADMIN_KEY, then configure existing workers.
pdserve serve --config examples/gateway.json --check
pdserve serve --config examples/gateway.json
```

The [gateway guide](docs/gateway.md) covers worker setup, the completion API, streaming, deadlines, admission, drain/resume, metrics, container deployment and the GPU smoke. The gateway runs without a vLLM installation; model workers run vLLM and Mooncake separately.

To start the workers and gateway together in an existing Linux vLLM 0.27.1 / Mooncake environment:

```sh
mkdir -p runs
bash scripts/serve_local.sh /path/to/model runs/dev 0 1 2
python examples/chat_client.py --model /path/to/model
```

The launcher stays running and cleans up its own processes on exit. The client example requires `pip install openai`. See [text chat and local deployment](docs/chat.md) for credentials, limits, supported messages and model naming.

The [Qwen2-7B A100 run](docs/results/chat-qwen2-7b-a100.md) exercised this launcher and standard-client buffered, repeated and multi-turn streamed requests on real 2P1D workers. It establishes functional integration; it does not rank routing policies or qualify production load.

The [bounded-scheduling A100 run](docs/results/queue-qwen2-7b-a100.md) exercised queue saturation, cancellation, replacement requests and shared-prefix waiting on the same real-model stack. See [queue configuration and the burst client](docs/scheduling.md) to try it.

| Capability | Current implementation |
| --- | --- |
| Client API | Text `/v1/chat/completions`, `/v1/completions` with text or token IDs, JSON/SSE and optional streaming usage; `/v1/models`. |
| P/D placement | Live worker health/load, prefill prefix affinity, independent decode choice, atomic reservations. |
| Prefill cost | Per-worker HTTP cost collection, bounded two-dimensional interpolation, separate cost reservations, engine/age/range fallback. |
| Request scheduling | Opt-in bounded queue, FIFO with bounded prefix holds, cancellation before dispatch, current-state rerouting and authenticated queue status. See [scheduling](docs/scheduling.md). |
| Decode planning | Optional congestion threshold and queue-aware decoder selection. See [decode planning](docs/decode-planning.md). |
| Lifecycle | Bounded admission, deadlines, HTTP cancellation, drain/resume, restart epochs, stale-cache fallback; completed prefill work is released separately from handoff ownership. |
| Online membership | Register, replace or withdraw workers from a desired topology file. Active requests keep their original worker generations during cutover. [Rollout guide](docs/worker-lifecycle.md) |
| Operations | Bearer authentication, separate admin key, readiness/liveness, stage and first-content metrics, JSON decision and terminal request logs. |
| Delivery | Installable wheel, CLI, non-root container, [CPU and container CI](https://github.com/nbzht/pd-serve-lab/actions/workflows/ci.yml), persistent local 1P1D/2P1D launcher and chat client. |
| Evaluation | Deterministic replay, vLLM result ingestion, stage traces, SLO regression reports. |

Use `pdserve gateway-report gateway.log --output gateway-report.json` to summarize terminal request logs, including outcome counts and first-content measurement coverage. These observations describe the gateway's HTTP path; client TTFT/TPOT and GPU performance still require a live benchmark. See [request observations](docs/gateway.md#request-observations).

The [recorded gateway run](docs/results/gateway-2p1d-a100.md) selected the warm prefiller with 48 measured prefix-hit tokens. An eight-request burst with a four-request admission budget completed four requests and returned four HTTP 429 responses; all reservations were released. This is a functional result with a tiny random checkpoint, not a production performance claim.

Use `pdserve profile-prefill` to collect isolated prefill costs from dedicated workers, then set `cost_profile` in the gateway configuration to route using those measurements. See the [collection-to-routing guide](docs/prefill-cost.md). This capability is opt-in and still needs realistic-model qualification; no sample performance profile is shipped as a hardware default.

## Architecture

```mermaid
flowchart LR
    Client --> Gateway[Admission / routing / lifecycle]
    Events[Health + load + KV events] --> Gateway
    Gateway --> P[Prefill pool]
    Gateway --> D[Decode pool]
    P -->|Mooncake KV transfer| D
    D -->|JSON / SSE| Gateway
    Gateway --> Metrics[Metrics + decision logs]
    Metrics --> Evaluation[Benchmark and regression toolkit]
```

The routing and lifecycle code lives in this repository. vLLM executes the model; Mooncake moves KV data. The handoff follows the upstream connector protocol, with attribution in [NOTICE](NOTICE). Reuse of additional backends is tracked against concrete compatibility and measurement gates.

## Run an experiment

The experiment toolkit uses the Python 3.10+ standard library. Define one workload, compare a baseline and candidates, and retain request traces, SLO metrics, stage measurements and input hashes. It can consume vLLM serving benchmarks and PD stage events or replay a configurable model on a CPU.

```sh
python -m pdserve experiment examples/routing-experiment.json --out-dir runs/routing
python -m pdserve experiment examples/interop/experiment.json --out-dir runs/interop
```

The first experiment replays two routers. The second compares synthetic fixtures shaped like vLLM detailed benchmark results. Each output directory contains `report.md`, `comparison.json`, one JSONL trace per arm and `run.json` with input and artifact SHA-256 hashes. Exit status `1` signals a failed regression gate and preserves the report. Exit status `2` signals invalid inputs or an output error. Use a fresh output directory for each run.

For a live benchmark, export the workload to vLLM `timed_trace` format, run upstream `vllm bench serve` on each deployment, then compare their detailed results through the same experiment command. Supply PD events to analyze internal stage delays. See [Live benchmarking and trace contracts](docs/benchmarking.md).

## Replay worker placement

```sh
python -m pdserve route examples/placement-events.jsonl --output placement.decisions.jsonl
```

The placement router ranks workers by queued work, reusable prefix blocks and the cost of host or remote reads. Replay the bundled worker updates to see how a busy queue, an event gap and a fresh snapshot change eligibility and placement. The [placement guide](docs/placement.md) documents the decision format and how its design relates to Dynamo, LMCache and Mooncake.

Use the [Mooncake 1P1D guide](docs/mooncake-1p1d.md) to start two vLLM workers, feed the prefiller's live KV replay events into the router, and check the upstream proxy and connector transfer counters.

The [live 2P1D comparison](docs/mooncake-2p1d.md) sends the same request shape through two routing policies on two prefills with one decoder. The [recorded A100 run](docs/results/mooncake-2p1d-a100.md) traces each decision to the prefiller that served it and its observed prefix hits.

## Inspect a routing change

| Router | GPU hits | Host hits | p95 prefill queue | p95 decode queue | p95 TTFT |
| --- | ---: | ---: | ---: | ---: | ---: |
| Round robin | 1 | 3 | 21.285 ms | 17.280 ms | 51.657 ms |
| Least loaded | 1 | 3 | 21.285 ms | 17.280 ms | 59.303 ms |
| Cache aware | 4 | 2 | 14.470 ms | 31.424 ms | 54.833 ms |

These results come from the bundled synthetic workload. In this scenario, cache affinity reduces prefill work and increases p95 decode queueing. Check the stage timeline before attributing a TTFT change to the router or to the cache.

To reproduce the least-loaded row or inspect one controller in isolation, use the single-run interface. Its trace is also compatible with [Trace SLO](https://github.com/nbzht/trace-slo).

```sh
python -m pdserve examples/cluster.json examples/prefix-bursts.jsonl --router least-loaded --trace load.trace.jsonl
```

## Workload and cluster inputs

Each JSONL line has an `id`, `arrival_us`, `prompt_tokens` and `output_tokens`. Supply `prefix_key` and `prefix_tokens` together for requests that share an exact prompt prefix. A key represents a fixed prefix token sequence within a run. Use a separate key when the sequence changes. Omit both fields for requests without a reusable prefix. The bundled [cluster profile](examples/cluster.json) defines worker counts, per-worker cache capacity in tokens, KV bytes per prompt token, fixed costs in microseconds, and link rates in bytes per microsecond.

- **Prefill** uses one FIFO queue per worker and linear cost for uncached tokens. The GPU and host prefix caches use worker-local LRU. Host hits pay a restore cost. GPU evictions can spill into host memory and charge the prefill worker a write cost. A host-only prefix can be reused through the worker's transient staging space.
- **KV transfer** uses one shared FIFO link. Every request ships the full prompt KV payload. A prefill cache hit reduces prefill work and leaves the transfer payload size unchanged in this model.
- **Decode** reserves one worker until the request finishes. The first output token arrives after a fixed cost. Further tokens have a fixed inter-token interval.
- **Routing** uses separate round-robin counters for prefill and decode. Least-loaded routing estimates prefill work ahead and picks the earliest available decode worker. Cache-aware routing adds the incoming request's estimated prefill cost at its current cache tier. Pending requests are scored at uncached cost, while their actual cache hit is determined at execution time.

The discrete-event model assumes serial workers, one transfer link, fixed token counts and homogeneous service rates per pool. It omits continuous batching, GPU memory traffic, network overlap and decode-side prefix reuse. Its synthetic numbers describe the configured model. See [DistServe](https://arxiv.org/abs/2401.09670) and [vLLM disaggregated prefilling](https://docs.vllm.ai/en/stable/features/disagg_prefill/) for real serving implementations and measurement context.

## Development

```sh
pip install '.[serve]' build
python -m unittest discover -s tests -v
python -m build
```

See [Contributing](CONTRIBUTING.md) for fixtures and adapter work and [Roadmap](ROADMAP.md) for deployment and research milestones.

Released under [Apache-2.0](LICENSE). See [NOTICE](NOTICE) for upstream attribution.
