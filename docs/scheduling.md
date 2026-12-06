# Bounded request scheduling

The scheduler holds tokenized requests before reserving either worker. It can absorb a short burst within an explicit budget and let a shared prefix become reusable before dispatch. This is an opt-in, single-gateway policy, independent of vLLM's internal scheduler.

## Enable a queue

Add these fields to a gateway configuration:

```json
{
  "max_inflight": 8,
  "max_pending": 32,
  "max_queue_wait_ms": 1500,
  "prefix_wait_ms": 100,
  "prefix_wait_min_tokens": 256
}
```

These are example limits, not calibrated hardware defaults. Choose them from your application's latency budget and offered load. Both `max_pending` and `max_queue_wait_ms` default to zero, preserving immediate rejection. Enable them together. `prefix_wait_ms` defaults to zero; a positive value requires `kv-aware` routing and must be shorter than `max_queue_wait_ms`. The prefix minimum counts complete reusable tokens, not prompt characters.

For the persistent local launcher:

```sh
mkdir -p runs
PDSERVE_MAX_INFLIGHT=8 PDSERVE_MAX_PENDING=32 PDSERVE_MAX_QUEUE_WAIT_MS=1500 \
PDSERVE_PREFIX_WAIT_MS=100 PDSERVE_PREFIX_WAIT_MIN_TOKENS=256 \
  bash scripts/serve_local.sh /path/to/model runs/queued 0 1 2
```

The launcher validates these settings before starting GPU workers. Text chat, text completions and token-ID completions share the same scheduler. No client extension is required.

Send a finite burst from another terminal (the client's `httpx` dependency is included in `.[serve]`):

```sh
python examples/burst_client.py --model /path/to/model --requests 16 --concurrency 8
```

The example emits every HTTP outcome and request ID, does not retry, and exits with status 1 if any request is rejected or fails. Increase concurrency beyond `max_inflight + max_pending` to exercise overload. Its finite concurrency-controlled burst is a client example, not an open-loop throughput benchmark.

## Ownership and limits

| State | Resource ownership and limit |
| --- | --- |
| Reading / tokenizing | The total accepted request count, including pending and dispatched requests, cannot exceed `max_inflight + max_pending`. Body and token limits still apply. |
| Pending | At most `max_pending` tokenized requests. No P/D lease, reserved compute estimate or connector handoff. |
| Dispatched | At most `max_inflight` gateway-owned P/D handoffs, also subject to each worker's limit and observed load. |
| Terminal | Queue entry or lease is removed exactly once, including cancellation, failure and timeout. |

The queue budget starts after tokenization. `request_timeout_s` starts at HTTP handler entry and includes upload, tokenization, queueing and the complete response. The earlier deadline wins. Queue-budget expiry returns 429; the total request deadline returns 504. Full admission/queue capacity returns 429 without inference dispatch. An unavailable pool returns 503, including when the pool loses its last eligible worker while requests wait.

Admission count and body/token limits bound retained request data; there is no disk-backed queue. The queue is local memory and is lost on process restart. Readiness remains independent of saturation. Backend request limits may cause queueing even when the gateway still has free handoff slots.

## Prefix waiting and fairness

1. After tokenization, compare the request's chained full-block hashes with existing gateway-owned handoffs. A shared prefix must exceed current authoritative resident overlap and meet `prefix_wait_min_tokens` to justify a hold.
2. Remember one existing owner and its worker generation. This records warming intent; it never inserts speculative blocks into the cache inventory or subtracts them from routing cost.
3. Wait at most `prefix_wait_ms`. A successful prefill HTTP response alone does not make the prefix resident. A valid KV inventory must contain the contiguous shared blocks on a healthy, undrained prefiller.
4. When residency is observed, the owner disappears/changes generation, or the prefix budget expires, return to ordinary placement. Recompute every candidate from current cache/load state. The selected worker can differ from the original owner.

Ready requests use FIFO order measured from entry into the tokenized queue. An intentional prefix hold can be bypassed by unrelated runnable work. After the hold ends, its original position is restored; newer arrivals cannot continually overtake it. Slow tokenization does not reserve a FIFO position. A wait never resets because another owner appears, so chains of hot requests cannot extend it indefinitely.

Capacity release, health/cache collection, admin drain/resume and shutdown wake waiters. Timers enforce queue/prefix budgets and health expiry even without another event. No worker is reserved until selection and reservation execute synchronously in one event-loop turn.

Canceling a pending request removes it before inference dispatch. After dispatch, the existing handoff cleanup applies: closing HTTP operations is not an acknowledged remote GPU abort. There is no automatic inference retry.

## Operate and diagnose

```sh
curl http://127.0.0.1:8000/admin/scheduler \
  -H "Authorization: Bearer $PDSERVE_ADMIN_KEY"
```

The authenticated endpoint reports `accepted`, `handoffs`, `pending`, `prefix_waiting`, configured capacities and `oldest_wait_ms`. It exposes no prompts or token IDs. `/metrics` adds `pdserve_pending` and `pdserve_handoffs`; the existing `pdserve_inflight` continues to count all accepted requests.

Queued requests record `queue_start` / `queue_end` and a `queue` stage duration, including expiry/cancellation. A dispatched queued request adds `queue_wait_ms` and `prefix_wait` to its route decision. Prefix outcomes are `not_waited`, `cache_observed`, `owner_lost` or `budget_expired`. Actual reuse credit remains in the selected candidate's `reused_tokens.gpu`. `cache_observed` describes a scheduling observation, not a guarantee that blocks cannot be evicted before worker execution.

The existing `gateway-report` includes successful queue durations and all terminal outcomes. Count rejected and canceled traffic when assessing offered-load behavior. A shorter successful-request latency caused by rejecting more traffic is not a routing improvement.

## Scope and design references

This release uses bounded FIFO with a bounded prefix exception. It does not implement tenant priorities, distributed admission, vLLM internal queue inspection, adaptive wait budgets or a measured wait-versus-recompute optimizer. The configured prefix budget is a policy knob, not a predicted time-to-cache. Event polling can take longer than that budget; such requests legitimately fall back to ordinary routing.

The ownership boundary and fairness rules above are this project's implementation. NVIDIA Dynamo also separates deferred dispatch from worker filtering and refreshes cache/load information for queued work; see its [router configuration](https://docs.nvidia.com/dynamo/knowledge-base/modular-components/router/configuration-and-tuning) (living documentation consulted 2026-12-06). This is a design reference, not a claim of compatibility with every current Dynamo feature. Runtime compatibility remains pinned to the repository's qualified vLLM/Mooncake profile; this change does not upgrade either dependency.
