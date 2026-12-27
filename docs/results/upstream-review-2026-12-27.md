# Upstream review, 2026-12-27

The latest published release notes were checked on this date. These signals guide the backlog. No runtime dependencies were upgraded.

| Project | Published release | Relevance |
| --- | --- | --- |
| vLLM | [v0.36.0](https://github.com/vllm-project/vllm/releases/tag/v0.36.0) | Notes cover KV attention changes. Keep the gateway's qualified runtime pinned while checking connector behavior separately. |
| Dynamo | [v1.8.0](https://github.com/ai-dynamo/dynamo/releases/tag/v1.8.0) | Release notes describe CPU-resident prefix routing. This motivates external-tier routing after restore completion and identity are observable. |
| Mooncake | [v0.3.14](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.14) | Transfer Engine notes describe load-aware lanes and multi-rail transfers. Leave transport scheduling to Mooncake. |
| LMCache | [v0.5.9](https://github.com/LMCache/LMCache/releases/tag/v0.5.9) | Release notes mention byte-preserving FP8 serialization and an eviction-aware offload test. Verify format compatibility before using external KV. |
| SGLang | [v1.0.1](https://github.com/sgl-project/sglang/releases/tag/v1.0.1) | Notes discuss draft prefill KV work. This is outside the current vLLM execution contract. |
| llm-d | [v1.1.0](https://github.com/llm-d/llm-d/releases/tag/v1.1.0) | Notes describe opt-in scheduling profile reload and configuration validation. The existing gateway topology reconcile remains the supported control surface. |

The local execution decision uses the [vLLM v0.27.1 connector implementation](https://github.com/vllm-project/vllm/blob/v0.27.1/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/mooncake_connector.py). Its scheduler returns no remote match when transfer parameters are absent. This is source evidence. The decoder configuration and actual execution still need an A100 run.

The next external-tier slice should establish store identity, completion and failure semantics before granting cache credit. A release note alone does not establish a usable restore interface for the pinned runtime.
