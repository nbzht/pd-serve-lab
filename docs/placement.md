# KV-aware prefill placement

The placement router ranks prefill workers using cache residency, the cost of retrieving cached blocks, and queued work. It consumes normalized inventory updates and emits a decision with the cost components and worker revisions used to compute it. Use `PlacementRouter` in a collector or control plane, or replay its input stream offline.

## Reference systems

| Reference | Design used here | Integration milestone |
| --- | --- | --- |
| [NVIDIA Dynamo](https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/kv-aware-routing/using-the-dynamo-frontend) | Score workers using prompt-prefix overlap and load. | Consume an engine's live KV events and compare placement policies on the same workload. |
| [LMCache](https://docs.lmcache.ai/developer_guide/architecture.html) | Model GPU, host and remote cache tiers with different retrieval costs. | Populate tier inventory and read cost from a storage backend's lookup and transfer measurements. |
| [Mooncake](https://github.com/kvcache-ai/Mooncake/blob/main/docs/source/design/architecture.md) | Keep cache location separate from execution and transfer. | Benchmark a concrete transfer connector under the request timelines and bandwidth counters already in the harness. |

The current integration boundary is normalized metadata. An engine or connector adapter owns token hashing, event delivery and execution. The caller verifies the selected epoch and dispatches the request. Dispatch-side admission and actual cache retrieval belong to the serving layer. Worker state is in memory and can be rebuilt by replaying authoritative snapshots.

The [live 2P1D probe](mooncake-2p1d.md) compares the policies against the same observed worker state before dispatching each measured request to its selected prefiller.

## Replay a placement scenario

```sh
python -m pdserve route examples/placement-events.jsonl --output placement.decisions.jsonl
python -m pdserve route examples/placement-events.jsonl --policy load-only --output load-only.decisions.jsonl
```

| Request | Selected worker | Reason |
| --- | --- | --- |
| `warm` | `p0` | Two GPU blocks and one host block make the prefix cheap to reuse. |
| `busy` | `p1` | `p0` reports more queued work, making `p1` faster even with remote reads. |
| `gap` | `p0` | The router detects a missing update from `p1` and waits for a full snapshot. |
| `recovered` | `p1` | A complete snapshot at the latest sequence restores its eligibility. |
| `stale` | — | The load reports for both workers have expired. |

The bundled stream is synthetic. The load-only policy uses the same worker eligibility and estimates full prefill cost. It routes `warm` to the idle `p1`, which lets you compare how cache reuse changes the first decision. A successfully replayed stream can include unplaced requests. Those rows carry `worker_id: null` and the corresponding exclusion reasons. Invalid messages make the command return status `2` and identify the input line.

## Routing message schema v1

Use one JSON object per line in delivery order. `schema_version` defaults to `1` and is emitted on each decision. Time fields use integer microseconds on a common collector clock. Producers must scope block IDs to a namespace that represents a compatible model revision, request isolation scope and cache layout. Each block ID identifies a complete, parent-dependent prefix block. A text chunk hash alone can match tokens under a different prefix, so producers must include parent context in the ID. The request and worker must agree on namespace and block size.

| Message | Required fields | Optional fields |
| --- | --- | --- |
| `snapshot` | `worker_id`, `epoch`, `seq`, `at_us`, `namespace`, `block_tokens`, `queue_us`, `ready`, `prefill_us_per_token`, `host_read_us_per_token`, `remote_read_us_per_token`, `blocks` | `schema_version` |
| `delta` | `worker_id`, `epoch`, `seq`, `at_us` | `queue_us`, `ready`, `add`, `remove`, `schema_version` |
| `route` | `request_id`, `namespace`, `block_tokens`, `prompt_tokens`, `prefix`, `at_us` | `schema_version` |

Inventory and update objects map `gpu`, `host` or `remote` to arrays of block IDs. A remote entry indicates that the worker can retrieve the block. The request passes its ordered full-block `prefix`. Any partial tail contributes to compute tokens. `queue_us` is the estimated work ahead on the worker. Update it independently of KV changes so that cache-only deltas cannot extend its freshness.

Epochs increase when a worker restarts. Sequence numbers increase by one within an epoch for incremental updates. An unknown worker, a new epoch delta or a sequence gap requires a new snapshot at or above the last observed revision. Older updates and repeated revisions are ignored. A snapshot at the last observed revision can repair an incomplete worker. A ready worker is eligible while its load sample is at most `--max-load-age-us` old, which defaults to 1,000,000 μs.

The score sums `queue_us`, the cost of uncached prompt tokens and the host or remote retrieval cost for reused tokens. At each contiguous cached prefix length, the policy uses the cheapest available copy of each block. It chooses the prefix length with the lowest cost and prefers longer reuse on an exact tie. Equal worker scores use worker ID as the tie-breaker. Each candidate records its chosen token counts, cost components and `(epoch, seq)`.
