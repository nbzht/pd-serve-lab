# Product architecture and development direction

PD Serve Lab is a serving gateway for teams that already use vLLM and want to run prefill and decode separately. Its product boundary is **request admission, state-aware placement and worker lifecycle**. vLLM owns model execution and prompt rendering; Mooncake owns transfer. The gateway should make that stack usable by an application and controllable by an operator.

The initial optimization target remains hot-prefix bursts: decide when to wait for reuse and when to recompute elsewhere. A useful product must also accept real client traffic, handle queues and worker replacement, and explain failures. A cost score or a benchmark alone cannot deliver that experience.

## Three connected responsibilities

```mermaid
flowchart LR
    Client[Chat / completion clients] --> Frontend[Validate and render once]
    Frontend --> Admission[Admission and deadlines]
    Admission --> Placement[Prefill and decode placement]
    State[Worker health / KV events / cost profiles] --> Placement
    Placement --> Lease[Owned P/D handoff]
    Lease --> P[vLLM prefill]
    P -->|Mooncake| D[vLLM decode]
    D --> Response[JSON / SSE response adapter]
    Response --> Client
    Operator[Operator] --> Lifecycle[Launch / drain / shutdown]
    Lifecycle --> State
```

1. **Application access.** Normalize requests before routing. For text chat, call the worker's native chat tokenizer once and send exactly the resulting IDs to P and D. Keep JSON/SSE formatting outside placement. Do not turn tool calls, multimodal input or reasoning-parser semantics into plain text silently.
2. **Request scheduling.** Use coherent cache/load observations to select a worker pair, reserve capacity atomically, and own the handoff through failure or completion. Pending work and connector ownership are different quantities. Future waiting must be bounded by both queue capacity and the request deadline.
3. **Worker lifecycle.** Make a local pool easy to run and stop, and make failures visible. Future registration/removal must retain old worker generations while requests still own them. A new process at an old address does not inherit the previous process's cache state.

## Implementation boundaries

| Module | Current responsibility | Next change belongs here |
| --- | --- | --- |
| `gateway/config.py`, `gateway/chat.py` | Strict request schemas and text-chat response formatting. | Explicit client capability additions; preserve compatibility rather than accepting unsupported fields. |
| `gateway/app.py`, `gateway/scheduler.py` | HTTP admission, bounded pending/prefix waiting, deadlines and response ownership. | Scheduling policy improvements justified by real offered-load behavior. |
| `gateway/backend.py` | vLLM tokenization, health/KV observation and Mooncake handoff. | Capability probes and upstream abort/state contracts. |
| `gateway/pool.py` | Eligible worker set, placement and work/capacity reservations. | Dispatch-time reevaluation and generation-aware worker registry. |
| `gateway/cost.py`, `placement.py` | Empirical service costs and cache/load ranking. | Prediction improvements justified by observed routing failures. |
| `vllm_kv.py` | Authoritative ordered cache updates. | Recovery/snapshot adapter and explicit freshness for additional tiers. |
| `scripts/serve_local.sh` | Persistent local pool startup, readiness, supervision and owned-process cleanup. | Deployment configuration and upgrades; not a distributed orchestrator. |

This is the current code boundary, not a claim that all future interfaces already exist. Extract a queue or registry module when that behavior is implemented; avoid a framework of unused abstractions.

## Ordered feature deliveries

| Order | User-visible result | Concrete design and completion condition |
| --- | --- | --- |
| 1. Application entry | Start a local pool and use a normal chat client, including multi-turn streaming. | Text Chat Completions, native template tokenization, shared P/D tokens, usage/finish frames, persistent launcher and runnable client. Implemented in this change; deployment evidence is recorded separately. |
| 2. Bounded admission and prefix waiting | A brief burst can wait within an explicit budget instead of immediately failing or duplicating every cold prefill. | Implemented: opt-in `max_pending`, `max_queue_wait_ms`, bounded `prefix_wait_ms`, cancellation-safe queue ownership and dispatch-time rerouting. Prefix waiters gain reuse credit only from authoritative KV inventory. Owner loss or prefix-budget expiry restores ordinary FIFO placement. See [scheduling](scheduling.md). |
| 3. Worker pool lifecycle | Add capacity, drain a worker and replace it without restarting the gateway or losing existing requests. | Authenticated registration/removal, compatibility checks and generation identifiers. Remove from eligibility immediately on drain; retain the old worker object until all leases close. Persist desired topology separately from observed readiness. |
| 4. Routing decisions beyond a fixed pair | Account for decode congestion and decide whether a request should use separated prefill at all. | Introduce a request plan only when multiple real execution paths exist. Qualify decode cache identity, capacity and connector behavior before direct-decode bypass. Compare complete client latency rather than prefill cost alone. |
| 5. Restore-versus-recompute | Recover a reusable prefix from an external tier when cheaper than recomputing it. | Reuse an upstream store/connector. Track cache scope, freshness, transfer capacity and restore completion. Recovery must distinguish pre-dispatch fallback from ambiguous post-dispatch work. Only then add host/remote candidates to live routing. |

Items 1–2 are implemented; items 3–5 remain planned behavior. The next implementation slice is worker registration/replacement with generation-owned leases. Real-model workloads inform scheduling thresholds while development continues. A milestone is a usable capability with error handling and documentation. Validation accompanies it; a growing test count is not a product milestone.

## Development discipline

Use the already authorized, working A100 environment as the default development target. Machine addresses and authentication remain in local private configuration, never in this public repository. Check available GPU resources each run and stop only processes created by the run. Keep model/runtime identities with results.

For each feature, state the application/operator problem, implement the full path through the owning modules, exercise it with a real caller, and document the remaining boundary. Review upstream implementations for reuse and licenses. Keep a small, ordered backlog; do not promote every upstream feature into this project's scope. HA, multi-model tenancy and a new inference engine are outside the current delivery sequence.

The detailed performance qualification remains in [ROADMAP.md](../ROADMAP.md). It must establish prediction accuracy and SLO benefit without blocking unrelated product functionality such as client access and worker lifecycle.
