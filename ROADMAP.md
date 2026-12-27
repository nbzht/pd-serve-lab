# PD Serve Lab development roadmap

Build a small, deployable prefill router for vLLM disaggregated serving. The immediate problem is **hot-prefix bursts**: many requests share cached context on one prefiller, but sending every request there creates a queue. Decide when waiting for reuse is cheaper than recomputing elsewhere.

Success means lower client-observed tail time to first token (TTFT), useful throughput within service-level objectives (SLO goodput), and predictable behavior when observations become stale. Cache-hit rate is a diagnostic, not the objective. The current implementation has not established a performance advantage.

## Product development sequence

The [architecture and delivery plan](docs/architecture.md) adds a product track alongside performance qualification. The gateway must support a complete application and operator workflow; measurements alone are not a release.

1. **Application entry — implemented:** text Chat Completions, one native rendering step, common P/D token IDs, JSON/SSE response adaptation, an interactive client and a persistent local 1P1D/2P1D launcher.
2. **Bounded pending requests and prefix waiting — implemented:** explicit queue capacity and wait deadline; cancel before dispatch; reevaluate placement when capacity/cache state changes; allow warm-prefix waiters only after authoritative residency confirms reuse. See [configuration and semantics](docs/scheduling.md).
3. **Worker lifecycle — implemented.** Apply desired membership to add, replace or remove workers online. Compatibility probes precede cutover. Tokenization calls and P/D leases pin their own generation during drain. [Rollout guide](docs/worker-lifecycle.md)
4. **Execution planning — implemented, qualification open.** Decode waiting thresholds and opt-in local execution use bounded capacity and explicit worker capability. [Decode planning](docs/decode-planning.md) describes the static comparison and remaining real-model qualification.
5. **KV restoration:** integrate an existing store/connector for host/remote restore-versus-recompute, with explicit completion/failure semantics.

These are ordered development slices, not a list of implemented features. The next product slice proceeds while real-model measurements qualify routing assumptions. Keep the detailed experimental gates below for performance claims.

## Starting point

The repository owns a serving gateway, live vLLM KV-event ingestion, cache-aware placement, bounded admission, request reservations and experiment reporting. The [A100 2P1D gateway run](docs/results/gateway-2p1d-a100.md) establishes functional routing and Mooncake handoff with a tiny random model. It does not qualify realistic-model performance.

Today, `pdserve/gateway/pool.py` estimates pending work from reservations and an observed request count multiplied by a configured constant. Completed prefill HTTP requests release their work estimate while retaining handoff ownership until request termination. The default `pdserve/placement.py` policy uses a fixed cost per uncached token. An optional [measured cost profile](docs/prefill-cost.md) now replaces the incoming service estimate and reservation with per-worker interpolation over uncached tokens and cached context. It falls back on expiry, engine change or uncovered work. Execution progress, continuous batching and prediction-error qualification remain open.

The first performance profile is one public 7–8B dense model with a pinned revision, two single-rank prefills and one decoder on one A100 host, using vLLM and Mooncake. Start from the already functionally qualified worker versions and record any compatibility changes. Freeze tokenizer, precision, block/hash configuration, scheduler settings and connector configuration for each comparison. Keep the decoder and transfer path the same across routing arms.

## What the project owns

| Component | Responsibility in the focused profile |
| --- | --- |
| PD Serve Lab | Request entry, prefill choice, cache freshness, pending-work accounting, bounded admission, lifecycle and decision/latency evidence. |
| vLLM | Tokenization, execution, scheduler behavior and authoritative KV events. |
| Mooncake | KV transfer through its existing vLLM connector. |

Generic cache-aware load balancing is established work. [Dynamo routing](https://docs.nvidia.com/dynamo/latest/knowledge-base/modular-components/router/routing-concepts) already combines cache credits with active load and supports duration-based prefill accounting. Establish a useful implementation and measured operating envelope; do not present a cache-plus-load score as a new algorithm or claim superiority without a qualified comparison.

## 1. Measure the routing decision

**Implemented foundation:** request-scoped monotonic stage observations, outcome-separated first-content metrics, terminal records for rejection/failure/cancellation, and `gateway-report` with sample coverage. The gateway observes HTTP boundaries; client TTFT/TPOT, realistic-model qualification and GPU/connector stage measurements remain open gates.

Connect each request to admission, dispatch, prefill response, decode dispatch, first streamed token and termination. Use monotonic durations within a process; do not subtract unsynchronized worker clocks. Separate HTTP stage durations from GPU compute and connector transfer time. A gateway-observed prefill response time is not a pure GPU-time label.

Record candidate cache overlap, observation age, pending work, score components and the selected worker. Keep inputs available for offline replay. Cache-event sequence gaps and restart epochs must invalidate reuse assumptions. Collect failures, rejections and cancellations as well as successful requests.

**Delivery gate:** realistic-model request-level TTFT/TPOT/E2E observations, explicit missing-measurement coverage, decision traces and backend identities. Verify that cancellation and worker restart cannot leave reservations stuck or reuse an old worker's cache inventory. Preserve the functional smoke as a fast compatibility check.

## 2. Establish a reproducible baseline

Use identical tokenized requests and open-loop arrival schedules across arms. Compare round robin, least loaded, cache-only affinity and the current static cache-plus-load policy. Add a pinned, supported Dynamo KV-router configuration as an external reference when its model, backend, topology and workload can be matched. Record additional stack differences and tuning; an unmatched comparison is descriptive, not an algorithm ranking.

| Workload family | Question |
| --- | --- |
| Fixed popular prefix with bursts | When does the queue on the warm worker outweigh reuse? |
| Changing popular prefix | How quickly does placement react, and does it oscillate? |
| Long/short prompts with mixed reuse | Are work estimates accurate, and do long requests starve? |
| Cold, low-reuse traffic | What overhead or regression does the router introduce? |

Sweep offered load from underloaded through saturation. Separate cold-start and warm-cache experiments, reset state between arms and alternate run order. Match output-length distributions and decode capacity. A saturated decoder can dominate TTFT regardless of prefill placement; report transfer and decode observations before attributing a latency change to the router.

**Delivery gate:** a runnable experiment bundle with pinned inputs, at least five independent repetitions per operating point, raw outcomes and uncertainty. Choose sample sizes adequate for the reported tail percentile. Set SLOs, improvement targets and regression tolerances before evaluating the candidate, not after seeing its results.

## 3. Predict the reuse-versus-recompute crossover

**Implemented capability:** `profile-prefill` collects isolated HTTP costs with verified cached-token usage; the serving path consumes the resulting per-engine grid, keeps static/profile reservation ledgers and explains conservative fallback. Synthetic protocol tests establish behavior only. **Next open gate:** collect real-model profiles, measure held-out errors and compare static/profile routing under the same burst workload. The remaining baseline and measurement gates above are not waived.

Replace fixed per-token constants with a bounded empirical model qualified for the selected model/GPU/runtime profile. Account for uncached tokens, cached context length and observable active work. Reusing a prefix does not make subsequent attention free. Establish a held-out prediction baseline before adding online adaptation.

Model pending-work progress without assuming vLLM is a serial FIFO server. The completed-prefill work estimate is already released independently from P/D handoff ownership. Extend accounting to work still executing using verified backend observations; keep decode occupancy separately owned. Verify completion, timeout, cancellation and restart transitions before changing that accounting.

Report error by workload regime and uncertainty relevant to choosing workers. Bound online updates, detect stale profiles and fall back to the qualified static policy when observations are insufficient. Log the fallback reason. The initial score predicts prefill readiness; validate its effect on full client TTFT rather than claiming to predict every downstream stage.

**Delivery gate:** demonstrate both sides of the measured crossover between waiting on a warm worker and recomputing on an idle one. Publish prediction errors and adverse cases. Evaluate held-out traces and workload phases as well as calibration requests.

## 4. Control hot-prefix overload

Use the qualified model and current reservations to distribute bursts without sending all arrivals to the same apparently idle worker. Preserve atomic reservations, bounded admission and conservative fallback. Add damping only when measured feedback noise or stale observations demonstrate a need.

Evaluate ablations for cache knowledge, progress accounting and adaptation. First establish what placement alone achieves with existing workers and the connector; explicit cache migration or replication is a later decision.

**Delivery gate:** meet the preregistered tail-TTFT target against the strongest qualified baseline on target workloads, within preregistered bounds on SLO goodput, TPOT, errors and cold-traffic regression. Publish non-winning cases. Count rejected and failed offered requests against SLO attainment, so shedding difficult requests cannot manufacture a latency win.

## 5. Deliver the narrow product reliably

Ship one documented deployment profile, versioned configuration, compatibility checks, a container, metrics and an evidence-producing benchmark command. Exercise reconnects, event gaps, worker restart, drain, overload and cancellation during sustained traffic. Qualify backend resource cleanup separately from closing an HTTP connection.

**Delivery gate:** another user can install from a clean checkout, reproduce a supported result, identify unsupported configurations and diagnose a bad routing decision. Publish limits for pool size, workload, resource use and test duration. A stable release requires a demonstrated operating envelope.

## Release progression

| Milestone | Deliverable | Acceptance evidence |
| --- | --- | --- |
| 0.1 foundation | Existing independent gateway and KV-event routing | Recorded 2P1D functional run and CPU failure tests. |
| 0.2 measurement | Request observations and realistic hot-prefix baseline | Workload matrix, complete outcomes and stage attribution. |
| 0.3 cost prediction | Qualified pending-work and reuse/recompute model | Held-out errors, lifecycle tests and crossover experiment. |
| 0.4 routing benefit | Burst handling with the qualified model | Preregistered comparisons, ablations and regression bounds. |
| 0.5 product qualification | Deployment, diagnostics and sustained tests | Clean install, fault matrix, duration/resource envelope. |
| 1.0 stable scope | Stable API/configuration for the qualified use case | External reproduction and upgrade/rollback behavior. |

Host offload, remote-cache selection, explicit KV migration/replication, cross-host RDMA scheduling, multi-model routing and HA remain later research directions. Promote one when the measured routing bottleneck justifies it. Text chat now supplies a concrete multi-turn client workload with shared, natively rendered token IDs; tools, multimodal and reasoning-parser semantics remain separate capabilities. Preserve existing experiments; distinguish simulated tier behavior from supported live paths.

Use the existing [experiment format](docs/benchmarking.md) and [gateway guide](docs/gateway.md). Each release contains a coherent behavior change, relevant tests, source attribution and reproducible evidence. Weekly reviews assess results and select the next bottleneck; they do not require manufactured commits or calendar-based releases.
