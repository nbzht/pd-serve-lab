# PD Serve Lab development roadmap

Build a deployable control plane for disaggregated LLM serving. It accepts requests, selects a prefill and decode worker, coordinates the handoff, and records the decision. The first target is a single-model vLLM deployment with Mooncake. A small team should be able to deploy it against existing workers and explain which queue, cache tier or transfer constraint drove a routing choice.

## What the project owns

| Component | Responsibility |
| --- | --- |
| PD Serve Lab | HTTP entry point, worker health and admission, prefill/decode placement, KV inventory, transfer scheduling, request lifecycle, and decision traces. |
| vLLM | Model execution, tokenization and cache events. The adapter scopes KV keys to model and tokenizer revisions, block geometry, and cache isolation scope. |
| Mooncake | The first KV handoff backend. Follow the upstream handoff protocol and reuse the connector for data movement. |
| LMCache | The first candidate for host KV offload. Qualify the exact worker and connector configuration for restore before using its cache availability in routing. |

[vLLM Mooncake connector](https://docs.vllm.ai/en/v0.34.0/features/mooncake_connector_usage/) · [Dynamo KV-aware routing](https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/kv-aware-routing/using-the-dynamo-frontend) · [LMCache architecture](https://docs.lmcache.ai/developer_guide/architecture.html) · [Mooncake architecture](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/architecture.md)

## Starting point

The repository includes an independent [serving gateway](docs/gateway.md), a placement engine, deterministic replay, vLLM benchmark ingestion, and a [recorded gateway 2P1D run](docs/results/gateway-2p1d-a100.md). The gateway directly coordinates P/D handoff and has bounded admission, failure cleanup, drain/resume and live KV affinity. It is an alpha service with a qualified functional profile, not a production-qualified serving platform.

## 1. Serving gateway

**Implemented.** `python -m pdserve serve --config CONFIG` serves a static worker pool for one model. `/v1/completions` supports text, token IDs and streaming, with bounded request duration and fail-fast admission. Routing blocks use the backend tokenizer and a verified hash contract. One request ID connects gateway logs and the backend adapter. HTTP 429 reports capacity limits and HTTP 503 reports an unavailable pool.

The gateway reuses `PlacementRouter` and the existing vLLM KV feed, dispatches directly to selected workers, refreshes health and load, and reserves estimated work before dispatch. Reservations are released on completion, cancellation or failure. `/readyz`, `/metrics`, authenticated drain/resume and structured decision logs are available.

**Evidence** The [gateway A100 run](docs/results/gateway-2p1d-a100.md) covers routing, transfer, streaming, concurrent admission and drain/resume. CPU tests cover busy-worker routing and failure cleanup. Sustained overload, realistic model sizes and additional vLLM versions still need qualification.

## 2. Worker lifecycle and independent decode placement

**Next milestone.** The process-local registry already tracks health, draining, engine epochs and independent cache freshness. Extend it with tested lifecycle transitions under real traffic: worker restart during prefill, decoder loss during SSE, gateway shutdown during a handoff, and expired replay recovery. Make backend abort acknowledgement explicit before reclaiming remote resources or allowing any retry.

Both workers are already selected independently with per-worker in-flight limits. Qualify 2P2D under asymmetric decoder load. Add chat completions after verifying backend chat-template token boundaries, then support request-level TTFT and TPOT observations. HTTP cancellation is implemented; acknowledged GPU/connector cleanup requires backend-specific evidence.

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

## Release progression

| Milestone | Concrete deliverable | Acceptance evidence |
| --- | --- | --- |
| 0.1 gateway foundation | Installable service, direct Mooncake handoff, KV affinity, admission and operations | CPU failure tests and the recorded 2P1D functional run. |
| 0.2 lifecycle and clients | Chat API, 2P2D qualification, backend cancellation contract, per-request latency | Real worker failures/restarts and asymmetric decode-load results. |
| 0.3 offload | One supported LMCache host path and tier-aware cost decisions | Evict/restore counter trace, measured restore cost and recomputation crossover. |
| 0.4 transfer control | Cross-host TCP/RDMA profiles and bounded transfer concurrency | Repeated link-pressure experiment with attributable stage latency. |
| 0.5 operations | Versioned deployment bundle, dashboard, upgrade/rollback and soak testing | Clean install, sustained workload, fault matrix and reproducible rollback. |
| 1.0 qualification | Stable API/configuration, supported compatibility matrix and documented resource envelope | Published correctness, failure, duration and capacity results on realistic models. |

Ship each milestone as a coherent code change with tests, documentation, upstream provenance and reproducible evidence. Do not attach a production-ready label to a milestone until its acceptance work is complete. Dates follow implementation and access to test resources; a weekly schedule is a review cadence, not a requirement to manufacture commits.

For performance comparisons, keep the offered load, model, topology and SLO fixed. Capture request-level failures, timestamps and backend versions in the existing [experiment format](docs/benchmarking.md).
