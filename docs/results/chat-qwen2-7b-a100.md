# Text chat with Qwen2-7B on A100

On 2026-12-01, the persistent local launcher served a locally cached **Qwen2-7B-Instruct** checkpoint on three NVIDIA A100-SXM4-80GB GPUs as **2P1D**. A standard OpenAI Python client completed buffered, repeated and multi-turn streamed Chat Completions through the gateway. This is real-model functional evidence, not a throughput, accuracy or routing-policy comparison.

## Environment

| Component | Value |
| --- | --- |
| vLLM | `0.27.1+cu129` |
| Container | `vllm/vllm-openai:v0.27.1-cu129-ubuntu2404`; exact image ID in the JSON artifact. |
| Mooncake | `0.3.14`, with the matching CUDA12 module supplied separately. |
| Client | `openai==2.53.0`, retries disabled. |
| Model | Locally cached Qwen2-7B-Instruct, BF16, 28 layers; configuration, tokenizer and all four weight shards are identified by size and SHA-256. The original upstream snapshot revision was not available. |
| Serving | One rank per worker, eager execution, 4096-token context, 16 sequences per worker, 0.35 GPU-memory fraction, 16-token blocks, sha256 cache hashes. |
| Network | One host, loopback HTTP, TCP Mooncake transfer, IPC KV-event replay; container networking disabled externally. |

The [JSON evidence](chat-qwen2-7b-a100.json) contains runtime versions, request results, route decisions, terminal observations, model hashes and SHA-256 hashes of every Python implementation file and launcher in the uploaded source bundle. The checked-out implementation matched that bundle when the result was recorded. Internal machine addresses, credentials and private filesystem locations are omitted.

## Observed behavior

| Request | Prompt / output tokens | Result |
| --- | --- | --- |
| Initial buffered text chat | 421 / 9 | Assistant message: “Prefill computes the prompt KV cache.” |
| Repeated buffered request | 421 / 9 | Same answer; selected candidate's contiguous KV inventory credited 416 reusable GPU tokens. This is a route observation, not a separately sampled P-worker hit counter. |
| Multi-turn streamed follow-up | 449 / 22 | One assistant-role chunk, generated content, a finish reason and final reported usage; stable chat response identity. |

The streamed answer was: “Decode generates new tokens from the computed context, translating or interpreting the information derived from the prefill process.” This confirms generated content reached the client; these three requests do not evaluate model quality.

Both API forms used native chat rendering followed by identical P/D token inputs. The decode-side usage reported cached tokens, including external KV supplied through the disaggregated path. Those counts are not interchangeable with the router's local prefix-overlap estimate and should not be added together.

All three terminal records reported success and the gateway's active-request gauge returned to zero. The launcher stopped its own worker groups, the container exited, and the three selected GPUs returned to 4 MiB baseline usage. Preexisting GPU process IDs on other cards were unchanged. vLLM shutdown logged Python resource-tracker warnings about a semaphore per worker; the container and GPU cleanup were verified, but this is not a claim of a warning-free upstream shutdown or backend abort acknowledgement.

## Reproduce the client path

Start `scripts/serve_local.sh` using the settings above and a matching model, then use the [chat client](../../examples/chat_client.py) or the SDK snippet below. Wait for the launcher's readiness message. A fresh run directory is required.

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="local", max_retries=0)
messages = [
    {"role": "system", "content": "You are a concise technical assistant. Answer only the latest question. "
     + "Prefill computes the prompt KV cache. Decode generates new tokens from that context. " * 24},
    {"role": "user", "content": "In one sentence, what does prefill do?"},
]
answer = client.chat.completions.create(
    model="qwen2-7b-instruct", messages=messages, temperature=0, max_completion_tokens=64)
messages += [{"role": "assistant", "content": answer.choices[0].message.content},
             {"role": "user", "content": "And how is decode different? Use one sentence."}]
with client.chat.completions.create(
    model="qwen2-7b-instruct", messages=messages, temperature=0,
    max_completion_tokens=64, stream=True, stream_options={"include_usage": True}) as stream:
    for chunk in stream:
        if chunk.choices:
            print(chunk.choices[0].delta.content or "", end="", flush=True)
client.close()
```

Use the configured API key when authentication is enabled. For exact warm-route reproduction, issue the initial request twice and allow the KV collector to catch up before the repeat. Larger concurrent loads, queueing policies, prediction accuracy, tools, reasoning parsers and sustained operation remain separate work.
