# PD Serve Lab development roadmap

Build a deployable control plane for disaggregated LLM serving. It accepts requests, selects a prefill and decode worker, coordinates the handoff, and records the decision. The first target is a single-model vLLM deployment with Mooncake. A small team should be able to deploy it against existing workers and explain which queue, cache tier or transfer constraint drove a routing choice.

## What the project owns

| Component | Responsibility |
| --- | --- |
| PD Serve Lab | HTTP entry point, worker health and admission, prefill/decode placement, KV inventory, transfer scheduling, request lifecycle, and decision traces. |
| vLLM | Model execution, tokenization and cache events. The adapter scopes KV keys to model and tokenizer revisions, block geometry, and cache isolation scope. |
| Mooncake | The first KV handoff backend. Reuse the upstream proxy during gateway development and the connector for data movement. |
| LMCache | The first candidate for host KV offload. Qualify the exact worker and connector configuration for restore before using its cache availability in routing. |

[vLLM Mooncake connector](https://docs.vllm.ai/en/v0.34.0/features/mooncake_connector_usage/) · [Dynamo KV-aware routing](https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/kv-aware-routing/using-the-dynamo-frontend) · [LMCache architecture](https://docs.lmcache.ai/developer_guide/architecture.html) · [Mooncake architecture](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/architecture.md)

## Starting point

The repository already includes a placement engine, deterministic replay, vLLM benchmark ingestion, and a [recorded 2P1D run](docs/results/mooncake-2p1d-a100.md). That run used a serial probe to choose between two fixed proxies. The next code deliverable is a long-running gateway that serves client requests through the same placement engine.

## 1. Serving gateway

Ship `python -m pdserve serve --config CONFIG` with a static worker pool for one model and a Linux 2P1D deployment. Implement `/v1/completions` for text, token IDs and streaming, with bounded request duration and ingress queue size. Derive routing blocks through the backend's tokenizer and hash contract. Carry a single request ID through gateway logs and the backend adapter. Return HTTP 429 at the gateway's admission limit and HTTP 503 when the worker pool cannot serve the request.

Reuse `PlacementRouter` and the existing vLLM KV feed. Initially dispatch through one upstream proxy per prefiller with a fixed shared decoder. Refresh worker health and queue observations independently of KV replay. Reserve the estimated in-flight work when accepting a route and release it on completion, cancellation or a failed dispatch. Expose `/readyz` and publish worker load and rejection counters through `/metrics`.

**Delivery gate** A client can point at one gateway URL, stream a completion, and correlate the selected prefiller with the worker that served it. Under controlled load, a cold worker can win when the hot worker's queue is long. Start with the [tested CUDA 12.9 profile](docs/results/mooncake-2p1d-a100.md) and qualify additional vLLM versions individually.

## 2. Worker lifecycle and independent decode placement

Add a worker registry with health, draining, and epoch changes. Separate serving availability from cache freshness. A healthy worker with a lost or stale event stream can serve in load-only mode after its cached affinity is invalidated. Restore cache-aware placement once its current inventory is recovered. Exclude unreachable or draining workers from new admission and let their active requests finish where possible.

Extend the adapter to select both workers for a handoff and support 2P2D with decode-side admission and a per-decoder in-flight budget. Add chat completions once the backend chat template and token boundaries are verified. Propagate cancellation to the backend. Retry only when the backend can confirm that the request has not been admitted.

**Delivery gate** Restart or drain each role during traffic. Verify worker selection, admission counts and cleanup across the failure, then run a 2P2D workload in which the two decode workers receive different amounts of work.

## 3. Host offload and tier-aware placement

Add a cache-backend adapter and qualify one LMCache host-offload configuration. Verify that the vLLM worker can use Mooncake handoff and LMCache restore together before enabling both connectors on it. Start with a bounded GPU and host budget and record lookup, eviction, restore bytes and restore time. Keep backend residency authoritative. Carry namespace and freshness through the lookup so the router can compare the cost of reusing a prefix with the cost of computing it again.

**Delivery gate** Evict a GPU prefix, restore it from host memory, and attribute the bytes and wait time to the request. Show that a sufficiently slow restore selects recomputation. Evaluate a shared cache backend after this path is repeatable.

## 4. Transfer scheduling across hosts

Extend Mooncake from single-host TCP to qualified cross-host TCP and RDMA configurations. Add link-aware placement, limits on simultaneous handoffs, and admission pressure from busy links and decoders. Track transfer queue time, bytes, duration, timeouts and connector errors under a shared request ID.

**Delivery gate** Compare fixed TCP and RDMA setups under the same workload. Under a burst, demonstrate bounded in-flight handoffs and attribute changes in tail TTFT to prefill, transfer or decode queueing.

## 5. Deployment and operations

Publish a container and a versioned configuration with a reproducible example deployment, a compatibility table and upgrade instructions. Add dashboards for TTFT, TPOT, SLO goodput, cache tier hits, handoff latency, and worker health. Package a Kubernetes deployment after the single-host and cross-host paths have stable settings and drain behavior.

**Delivery gate** Bring up the documented deployment from a clean checkout, collect its metrics, drain a worker, and roll back a gateway upgrade without losing the configuration or the ability to explain routing behavior.

## First gateway changes

1. Add the configuration, gateway entry point and backend dispatch adapter. Exercise one streaming request through the selected prefiller's proxy.
2. Connect live load and worker health to placement. Add an atomic reservation and release around dispatch, with tests for timeouts and cancellation.
3. Publish one runnable 2P1D gateway deployment and compare load-only and cache-aware routing on the same request trace.

For performance comparisons, keep the offered load, model, topology and SLO fixed. Capture request-level failures, timestamps and backend versions in the existing [experiment format](docs/benchmarking.md).
