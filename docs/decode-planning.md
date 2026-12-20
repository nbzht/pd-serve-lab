# Decode congestion and admission

Set `max_decode_waiting` alongside the bounded queue to defer dispatch when every decoder has reached its observed waiting-request threshold.

```json
{"max_pending":32,"max_queue_wait_ms":1500,"max_decode_waiting":4}
```

The same fields can be passed to the local launcher through `PDSERVE_MAX_PENDING`, `PDSERVE_MAX_QUEUE_WAIT_MS` and `PDSERVE_MAX_DECODE_WAITING`. The threshold is optional. With it enabled, eligible decoders are ordered by waiting count, then occupied capacity fraction. A queued request holds no prefill or decode lease. The scheduler reevaluates both roles when observations change or capacity is released. Queue expiry returns 429 and the total request deadline returns 504.

The gateway reads vLLM's running and waiting gauges at each health poll. The existing worker capacity limit still applies. The route decision includes the decoder generation, observed counts and local reservations. The admin worker inventory exposes both counts.

The waiting gauge includes backend scheduling constraints and can lag current work by a poll interval. Running requests can be continuously batched. The threshold is an admission policy and requires tuning for each workload. The execution path uses the existing Mooncake handoff. Local prefill on a decode worker requires a separately qualified backend configuration and cache identity.

The [vLLM metrics reference](https://docs.vllm.ai/en/stable/usage/metrics/) defines the gauges. The [Dynamo routing guide](https://docs.nvidia.com/dynamo/v1.4.0/knowledge-base/modular-components/router/routing-concepts) describes projected decode load. Reviewed 2026-12-20.

The release check on 2026-12-20 found [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0), [Dynamo v1.8.0](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0), [Mooncake v0.3.14](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.14), [LMCache v0.5.9](https://github.com/LMCache/LMCache/releases/tag/v0.5.9), [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) and [llm-d v1.1.0](https://github.com/llm-d/llm-d/releases/tag/v1.1.0). Runtime qualification remains on vLLM 0.27.1 and Mooncake 0.3.14.
