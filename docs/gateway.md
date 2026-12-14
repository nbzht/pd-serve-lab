# Serving gateway

The gateway is an independently installed ASGI service. It owns request admission, live worker observations, cache-aware prefill placement, decode placement, and the Mooncake HTTP handoff. Workers own model execution and KV memory. The supported deployment uses one gateway process, one model, one data-parallel rank per worker and GPU-resident KV blocks. Configure workers inline or manage online membership with a [desired topology file](worker-lifecycle.md).

## Install and configure

```sh
python -m venv .venv
. .venv/bin/activate
pip install '.[serve]'
export PDSERVE_API_KEY=$(python -c 'import secrets; print(secrets.token_hex(24))')
export PDSERVE_ADMIN_KEY=$(python -c 'import secrets; print(secrets.token_hex(24))')
pdserve serve --config examples/gateway.json --check
pdserve serve --config examples/gateway.json
```

Edit the example's model and worker origins for your deployment. Each origin must have no path, credentials, query or fragment. The model identifier must appear in every worker's `/v1/models`. Unknown configuration keys fail startup. API and admin credentials are read from the named environment variables; their values are absent from configuration files and request logs. An unset `admin_api_key_env` disables admin endpoints. An unset `api_key_env` permits unauthenticated inference for a private local test.

All P and D workers must have the same immutable model weights, tokenizer, block size and cache hash configuration. The gateway checks advertised model name, vLLM version and the prefiller's rank topology, but cannot prove that two identically named models contain identical weights. Use immutable model revisions in deployment automation. Set `PYTHONHASHSEED=0`, `VLLM_KV_EVENTS_USE_INT_BLOCK_HASHES=0`, `--block-size 16`, `--enable-prefix-caching` and `--prefix-caching-hash-algo sha256` on every worker for the example. Match `hash_seed` and `block_tokens` in the gateway. Only single-cache-group models are supported for affinity.

The prefiller uses `MooncakeConnector` with `kv_role=kv_producer`, a distinct `VLLM_MOONCAKE_BOOTSTRAP_PORT`, and a ZMQ publisher with a replay endpoint and topic `pd-kv`. The decoder uses `kv_role=kv_consumer`. See the commands in [the smoke launcher](../scripts/mooncake_smoke.sh). For workers on separate hosts, the configured bootstrap address must be reachable from the decoder, not just from the gateway. Cross-host operation is an unqualified deployment profile.

## Client contract

```sh
curl http://127.0.0.1:8000/v1/completions \
  -H "Authorization: Bearer $PDSERVE_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","prompt":"Explain prefix caching.","max_tokens":64,"stream":true}'
```

`/v1/completions` accepts one text prompt or one list of token IDs. Supported sampling fields are `max_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stop` and `ignore_eos`. `stream` selects SSE; `stream_options.include_usage` requests reported usage. Extra fields return 400, including client-supplied KV transfer metadata. Text is tokenized by a healthy prefiller and the same token IDs go to both selected workers. The gateway generates `X-Request-Id` and returns `X-PD-Prefill` and `X-PD-Decode` for correlation. `/v1/models` advertises the configured model. Text chat is available at `/v1/chat/completions`; see [the chat and persistent-deployment guide](chat.md). Batching, tools, multimodal input, LoRA, cache salts and multiple choices remain unsupported.

| Result | Meaning |
| --- | --- |
| 200 JSON | Both handoff requests completed and the decoder returned a completion. |
| 200 SSE followed by `[DONE]` | The decoder stream and prefiller both completed. |
| 400 | Invalid input, unsupported field, wrong model or configured token/body limit. |
| 401 | Missing or incorrect bearer key. |
| 429 | Admission/queue capacity is exhausted or the queue wait budget expired. |
| 503 | No fresh, healthy, undrained P/D pair is available. |
| 502 / 504 | Backend failure / deadline before response headers. |
| SSE `error` without `[DONE]` | Failure after streaming headers. HTTP status can no longer change. |

`request_timeout_s` covers upload, tokenization, queueing, both handoff requests and streaming. The response writer has an additional bounded 100 ms to flush a terminal SSE error; a stalled downstream connection is closed when this window expires. Input bodies have a byte limit; non-streaming backend responses are limited to 16 MiB and incomplete SSE frames to 1 MiB. By default, requests exceeding capacity fail immediately. Enable `max_pending` and `max_queue_wait_ms` for bounded waiting, with optional `prefix_wait_ms` for shared-prefix bursts; see [request scheduling](scheduling.md) for ownership, fairness and configuration. There is no automatic inference retry. A retry following an ambiguous handoff could duplicate work, so the caller decides when to retry.

## Routing and ownership

```mermaid
flowchart LR
    C[Completion client] --> A[Admission and tokenization]
    A --> Q[Bounded pending / prefix wait]
    Q --> R[Fresh placement and atomic reservation]
    H[Health, load, bootstrap epoch] --> R
    K[Contiguous KV event replay] --> R
    R --> P[Selected prefill worker]
    R --> D[Selected decode worker]
    P -->|Mooncake KV transfer| D
    D --> S[Response stream]
    S --> C
    P --> W[Release completed prefill work estimate]
    S --> L[Release handoff ownership]
```

Prefill scoring reuses `PlacementRouter`. Queue cost is the larger of gateway-reserved work and the observed request count times `queue_us_per_request`. The new request's uncached tokens add `prefill_us_per_token` each. These coefficients are explicit heuristics, not calibrated latency predictions. A busy warm worker can lose to a cold idle worker. Decoder selection minimizes the larger of local reservations and observed requests, then worker ID. Each role has a `max_inflight` limit. Reservation and release run synchronously on the same event loop; no other request can interleave between selection and reservation.

For measured service costs, collect a profile with `pdserve profile-prefill` and configure `cost_profile`. The gateway then interpolates per-worker durations over uncached tokens and cached context, maintaining a separate profiled reservation ledger. If any eligible candidate or pending request is uncovered, the whole decision falls back to the static policy with explicit reasons in the route log. See [measured prefill costs](prefill-cost.md) for collection, expiry/engine fencing, the retained queue heuristic and qualification limits.

The prefill work estimate is released when its successful HTTP response has been fully read. A long-running decode therefore no longer contributes that completed work to subsequent prefill queue scores. Both workers' `inflight` handoff counts remain reserved until the whole request is closed, because a prefill response does not acknowledge remote KV-buffer release. Observed backend load can still conservatively affect scoring until the next poll. `/admin/workers` exposes `reserved_prefill_us` separately from `inflight`; `/metrics` exposes `pdserve_prefill_reserved_seconds` by prefiller.

Hashing follows the qualified vLLM sha256/pickle protocol. At least the final prompt token is recomputed; aligned prompts cannot claim reuse of every token. Routing intersects only the requested prefix with each worker inventory, avoiding a copy of the entire KV inventory per request.

Health collectors run independently per worker. Version mismatch, missing load gauges or a failed health/bootstrap request make that worker ineligible. Load observations expire after `health_ttl_s`. A changed Mooncake engine ID advances the prefiller epoch and clears its cache inventory. A missing, invalid or discontinuous KV replay clears cache affinity while retaining serving availability; that worker can receive uncached work. Recovery requires a contiguous replay from sequence zero for the current engine. If the upstream replay ring has already lost its beginning, affinity stays disabled until the publisher is restarted or a future snapshot adapter can reconstruct residency.

Each request owns the prefill task, decode task and response stream. Failure, deadline or disconnect cancels pending HTTP operations and closes the decode stream, then releases both reservations exactly once. This proves gateway-side cleanup. It does not constitute an acknowledged remote GPU abort: backend work or connector state may survive an HTTP disconnect until the worker handles it. There is no retry after dispatch.

## Drain, metrics and shutdown

```sh
curl http://127.0.0.1:8000/admin/workers -H "Authorization: Bearer $PDSERVE_ADMIN_KEY"
curl -X POST http://127.0.0.1:8000/admin/workers/p0/drain -H "Authorization: Bearer $PDSERVE_ADMIN_KEY"
curl -X POST http://127.0.0.1:8000/admin/workers/p0/resume -H "Authorization: Bearer $PDSERVE_ADMIN_KEY"
```

Draining stops new tokenization calls and handoffs on that worker. Wait for both `inflight` and `tokenizing` to reach zero before proceeding with backend shutdown. Drain state is process-local and resets on restart. `/healthz` reports the process is alive. `/readyz` returns 503 when either role has no available worker. Readiness is independent of temporary request saturation.

`/metrics` exposes completion-request outcomes (including authentication, validation and capacity rejection), route counts by worker pair, in-flight requests, request duration, worker readiness and cache-inventory readiness. Metrics and health endpoints are unauthenticated for private monitoring; restrict their network reachability.

## Request observations

The `pdserve.requests` logger emits a route record and exactly one `request_end` record for each handled completion request, including rejection, timeout and cancellation. Terminal records have `schema_version: 1`, request ID, model/policy, worker IDs, prefiller epoch, outcome, known token counts, `elapsed_s`, `first_content_s`, `offsets_us` and `durations_s`. They omit prompt text, prompt token IDs, generated text, credentials and raw backend errors. Observations remain bounded per in-flight request; the application retains no history in memory. Configure log retention in the deployment. An abrupt process crash or lost log delivery can omit terminal records.

All offsets are measured from handler entry on the gateway's monotonic clock. Markers cover admission, optional tokenization, routing, P/D dispatch, prefill HTTP response, decode HTTP headers, first body bytes, first nonempty completion text, body EOF, response completion and terminal cleanup. P and D requests start concurrently; their durations overlap and must not be added into a serial latency breakdown.

| Observation | Meaning and limitation |
| --- | --- |
| `pdserve_stream_first_content_seconds{outcome}` / `first_content_s` | Time to the first complete SSE event with nonempty `choices[].text`, before forwarding it. Comments, empty text, usage and `[DONE]` do not count. This is gateway-observed first-content latency, not client-observed TTFT or an exact token timestamp. |
| `pdserve_stage_seconds{stage,outcome}` / `durations_s` | Available paired intervals: `tokenization`, `queue`, `routing`, `prefill_http`, `decode_headers`, `decode_body`. HTTP durations include backend queueing and transport; they do not isolate GPU compute or KV transfer. Decode-body duration may include downstream backpressure. |
| `completion_tokens` | The decoder's reported usage, if present; otherwise null. SSE records may contain several tokens, so chunk count is never used as a token count. |
| `pdserve_request_seconds` / `elapsed_s` | Handler-to-cleanup duration, including rejection. The histogram mixes outcomes; use outcome counts and the report's separated distributions when comparing runs. |

Buffered JSON completions have no first-content sample. A failed stream that emitted content retains its observation under the failure outcome; it does not enter the successful stream distribution. TPOT and SLO goodput still require a client benchmark with reliable token and run-duration measurements. Continue using [vLLM benchmark ingestion](benchmarking.md) for those results.

Collect a run and summarize its terminal records:

```sh
pdserve serve --config examples/gateway.json 2> gateway.log
# Run clients while the gateway is serving, then stop it gracefully.
pdserve gateway-report gateway.log --output gateway-report.json
```

The report includes outcome counts, success fraction, first-content sample coverage, nearest-rank p50/p95/p99 in milliseconds, successful stage distributions, elapsed time by outcome and the source log SHA-256. It ignores ordinary server and route log lines, rejects malformed JSON/terminal records, duplicate request IDs and mixed model/policy profiles, and refuses to overwrite an existing report. Keep each runtime/configuration experiment in its own log with its deployment manifest. Null percentiles mean no observation, not zero latency; small-sample tails are descriptive only. The report does not infer throughput or goodput from sums of overlapping request durations.

After installing the package, run `python scripts/gateway_observations_smoke.py --out-dir runs/http-smoke` to exercise real loopback HTTP with synthetic P/D workers. It checks streamed and buffered completions, a real client disconnect, validation/auth rejection, reservation cleanup and the report CLI. The output directory must be new. CI runs this CPU-only protocol check on Python 3.10 and 3.12; its timing values are not GPU or model-performance evidence.

## Shutdown

Uvicorn runs one process with a 15-second graceful shutdown window. Longer requests are cancelled when this window ends. Membership in `topology_file` can be applied online. Other gateway settings take effect at restart. Reserve counts are process-local. Use one gateway per exclusive worker pool in this release.

## Container

```sh
docker build -t pdserve:local .
docker run --rm --network host \
  -v "$PWD/examples/gateway.json:/etc/pdserve/gateway.json:ro" \
  -e PDSERVE_API_KEY -e PDSERVE_ADMIN_KEY pdserve:local
```

This example targets Linux host networking with existing workers. It runs as UID 10001. TCP replay endpoints work across the container boundary; IPC endpoints additionally require a shared socket-directory mount and compatible permissions. TLS termination, ingress policy and worker credentials belong to the deployment. Set `backend_api_key_env` if the worker HTTP APIs require a shared bearer token. Bootstrap and ZMQ endpoints also need a trusted network.

## Reproduce the GPU check

In a Linux environment with vLLM 0.27.1, the matching Mooncake CUDA build, and three reserved GPUs:

```sh
python scripts/mooncake_fixture.py /tmp/pdserve-model
PD_GPU_MEMORY_UTILIZATION=0.12 bash scripts/gateway_smoke.sh \
  /tmp/pdserve-model /tmp/pdserve-gateway-run 0 1 2
```

Two GPU arguments run a 1P1D check; three run 2P1D. The launcher creates a new output directory, starts loopback workers and the gateway, exercises text, token IDs, SSE, concurrent admission, drain and resume, then stops its own process groups. `evidence.json` checks route selection against real prefix-cache counters and decode external-cache hits. It also compares gateway prefix hashes with the installed vLLM implementation. The random tiny checkpoint is for protocol correctness; it provides no language-quality or throughput evidence.

The qualified GPU profile is vLLM 0.27.1 with the CUDA 12.9 image and Mooncake 0.3.14's CUDA 12 build. vLLM 0.34.0 is accepted by the adapter but needs its own end-to-end gateway qualification. Higher DP ranks, 2P2D, host offload, RDMA and production load are separate delivery gates in the [roadmap](../ROADMAP.md).
