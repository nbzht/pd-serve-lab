# Text chat and local deployment

`POST /v1/chat/completions` supports text conversations with JSON or streamed responses. It uses the same admission, cache-aware routing, Mooncake handoff and cleanup as the completion API. Chat rendering currently targets vLLM **0.27.1**.

## Start a persistent pool

In a Linux environment with the qualified vLLM/Mooncake CUDA builds and this package installed, select two or three idle GPUs:

```sh
pip install '.[serve]'
export PDSERVE_API_KEY=your-local-client-key
export PDSERVE_ADMIN_KEY=your-separate-admin-key
mkdir -p runs
PDSERVE_MODEL_NAME=qwen2-7b-instruct \
  bash scripts/serve_local.sh /path/to/Qwen2-7B-Instruct runs/chat-dev 0 1 2
```

The example starts two prefills, one decoder and the gateway, then stays running. Two GPU arguments start 1P1D. The run directory must be new and its parent must exist. The default gateway origin is `http://127.0.0.1:8000`; worker and bootstrap ports occupy the following local ports. Readiness is reported once a P/D pair is healthy. Ctrl-C stops the process groups created by this launcher. A child process exit terminates the deployment and retains logs; there is no automatic restart or cross-host supervision.

The launcher checks that selected GPUs have no compute processes and less than 256 MiB used, checks ports and the pinned vLLM release, and uses TCP Mooncake transfer. This check is not a cluster reservation; obtain exclusive access through your environment's allocator on shared machines. GPU UUIDs are accepted. All endpoints bind to loopback; use SSH forwarding for a remote development host. The bootstrap and KV event endpoints must not be exposed as public APIs.

| Environment setting | Default |
| --- | --- |
| `PD_PYTHON` | `python`, from the selected vLLM environment. |
| `PDSERVE_PORT` | `8000`; gateway port and base for worker/bootstrap ports. |
| `PDSERVE_MODEL_NAME` | Model argument; advertised name and request `model`. |
| `PDSERVE_MAX_MODEL_LEN` | `4096`. |
| `PDSERVE_MAX_OUTPUT_TOKENS` | `256`; prompt allowance is context minus this value. |
| `PDSERVE_GPU_MEMORY_UTILIZATION` | `0.60`; fraction per worker. |
| `PDSERVE_START_TIMEOUT` | `600` seconds. |
| `PDSERVE_API_KEY`, `PDSERVE_ADMIN_KEY` | Optional client/admin credentials; only environment-variable names enter the generated config. |

The launcher uses eager execution, one rank per worker, at most 16 sequences per worker, a 16-token block and sha256 prefix hashes. It is a reproducible local deployment profile, not a production tuning recommendation. Existing independently managed workers can continue using `pdserve serve --config ...` instead.

## Call with a client

```sh
pip install openai
python examples/chat_client.py --model qwen2-7b-instruct
```

The example maintains conversation history and streams each answer using the OpenAI Python client's Chat Completions interface. Its base URL can be changed with `--base-url`; it reads `PDSERVE_API_KEY`. Automatic inference retries are disabled. The gateway is stateless with respect to conversation history: send previous messages on every turn. A response's request ID and P/D headers remain available for diagnosis.

```sh
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $PDSERVE_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen2-7b-instruct","messages":[{"role":"system","content":"Answer concisely."},{"role":"user","content":"What does prefill do?"}],"max_completion_tokens":64,"stream":true,"stream_options":{"include_usage":true}}'
```

Supported roles are `system`, `developer`, `user` and `assistant`, subject to the model's template accepting them. Content is a string or an array of `{ "type": "text", "text": "..." }` parts. An optional message `name` is forwarded to rendering. Sampling supports `temperature`, `top_p`, `top_k`, `seed`, `stop`, `ignore_eos`, and either `max_tokens` or `max_completion_tokens` (not both). Omitting the output limit uses 16 tokens. `stream_options.include_usage` requires `stream: true` and is also supported on `/v1/completions`.

Tools, tool-role messages, images/audio, JSON-schema output, reasoning extraction, client templates, assistant-message continuation, cache salts, multiple choices and Responses API are not supported. Unsupported fields return 400 before backend dispatch. Use a non-reasoning text model for this profile; generated text is not run through a reasoning or tool parser. A model that emits reasoning tags will expose them as ordinary text.

## Token and response contracts

The gateway calls the worker's `/tokenize` endpoint with the complete messages, `add_generation_prompt=true`, `continue_final_message=false` and `add_special_tokens=false`. The deployed vLLM chat template owns special-token insertion. Both selected workers then receive **identical token IDs through `/v1/completions`**, so neither renders the chat again. Model weights and tokenizer must match across the pool. Template rendering errors return 400 without creating a P/D reservation.

The response adapter converts decoder text into `message.content` or `delta.content`, emits one initial assistant-role chunk, preserves finish reasons and reported usage, and uses a stable `chatcmpl-` ID derived from the gateway request ID. Usage is optional unless requested and available from the backend; it is not inferred from frame counts. A usage chunk has empty choices. `[DONE]` is sent only after both P and D finish. A failure after headers produces the existing SSE error contract without `[DONE]`.

First-content observations are taken from the underlying decoder text, so the synthetic assistant-role chunk is not counted as a token. Terminal logs add `api: "chat.completions"` or `"completions"` and still omit messages, token IDs and generated content. Keep separate runs for API/traffic profiles when evaluating latency.

The rendering adapter follows the inspected [vLLM 0.27.1 tokenization protocol](https://github.com/vllm-project/vllm/blob/6e448d0ea9bf3d88d898b65449ca6dc2aec170ac/vllm/entrypoints/serve/tokenize/protocol.py) and [tokenization serving path](https://github.com/vllm-project/vllm/blob/6e448d0ea9bf3d88d898b65449ca6dc2aec170ac/vllm/entrypoints/serve/tokenize/serving.py). Upstream remains responsible for model-specific rendering; this project owns the shared-token handoff and client response lifecycle.

See the [recorded Qwen2-7B A100 integration](results/chat-qwen2-7b-a100.md) for actual client results, artifact hashes and scope limits.
