# Decode congestion and admission

Set `max_decode_waiting` alongside the bounded queue to defer dispatch when every decoder has reached its observed waiting-request threshold.

```json
{"max_pending":32,"max_queue_wait_ms":1500,"max_decode_waiting":4}
```

The same fields can be passed to the local launcher through `PDSERVE_MAX_PENDING`, `PDSERVE_MAX_QUEUE_WAIT_MS` and `PDSERVE_MAX_DECODE_WAITING`. The threshold is optional. With it enabled, eligible decoders are ordered by waiting count, then occupied capacity fraction. A queued request holds no prefill or decode lease. The scheduler reevaluates both roles when observations change or capacity is released. Queue expiry returns 429 and the total request deadline returns 504.

The gateway reads vLLM's running and waiting gauges at each health poll. The existing worker capacity limit still applies. The route decision includes the decoder generation, observed counts and local reservations. The admin worker inventory exposes both counts.

The waiting gauge includes backend scheduling constraints and can lag current work by a poll interval. Running requests can be continuously batched. The threshold is an admission policy and requires tuning for each workload.

## Optional local execution

For a decoder that can also run ordinary vLLM requests, set `supports_local_prefill` on that decoder and enable the gateway's `direct_decode_min_savings_ms`. For example, merge these fields into the gateway configuration and decoder entry respectively.

```json
{"direct_decode_min_savings_ms": 10}
```

```json
{"id": "d0", "url": "http://decoder:8000", "supports_local_prefill": true}
```

The flag is an operator assertion. Qualify the decoder with the same model, tokenizer, attention layout and sampling configuration as the prefill workers. Verify that a normal completion without `kv_transfer_params` succeeds on the decoder and that the Mooncake consumer still accepts transferred requests. The gateway supports this option with vLLM 0.27.1 only. The normal worker health checks do not establish connector capability.

The planner compares the selected prefill worker's estimated queue plus static prefill cost with a decoder's estimated queue plus a cold local prefill cost. It chooses local execution only when the estimated saving exceeds the configured margin, or when every prefill worker is at its capacity limit. A healthy prefill pool is still required. Local execution requires zero observed decoder waiters. Decoder capacity and the optional waiting threshold apply to both paths. The local estimate gives no credit for decoder cache hits and does not model transfer time. These are estimates, with no measured performance advantage established.

Local requests go only to the decoder, with the same token IDs and response adaptation used for PD requests. Their estimated prefill work remains reserved until the request terminates. There is no automatic replay or PD fallback after dispatch, including on backend failure. The response exposes `X-PD-Execution: local` or `pd`. Prefill headers are present only for PD requests. Route logs include the estimates and selected mode. The `pdserve_local_routes_total` counter and `pdserve_local_reserved_seconds` gauge expose local execution.

The [vLLM 0.27.1 Mooncake connector](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py) returns no remote match when transfer parameters are absent. Real-model qualification of the local path remains open.

The [vLLM metrics reference](https://docs.vllm.ai/en/stable/usage/metrics/) defines the gauges. The [Dynamo routing guide](https://docs.nvidia.com/dynamo/v1.4.0/knowledge-base/modular-components/router/routing-concepts) describes projected decode load. Reviewed 2026-12-20.

The release check on 2026-12-20 found [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0), [Dynamo v1.8.0](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0), [Mooncake v0.3.14](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.14), [LMCache v0.5.9](https://github.com/LMCache/LMCache/releases/tag/v0.5.9), [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) and [llm-d v1.1.0](https://github.com/llm-d/llm-d/releases/tag/v1.1.0). Runtime qualification remains on vLLM 0.27.1 and Mooncake 0.3.14.
