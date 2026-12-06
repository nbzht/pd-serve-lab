# Bounded scheduling with Qwen2-7B on A100

On 2026-12-06, the gateway's queue and prefix-wait path ran against real vLLM/Mooncake 2P1D workers using Qwen2-7B-Instruct. The run completed six inference requests, rejected one excess request, and canceled one pending request before dispatch. The [machine-readable record](queue-qwen2-7b-a100.json) includes request IDs, route decisions, terminal observations, scheduler snapshots, runtime identities and SHA-256 hashes of the executed source files.

## Deployment

- Three idle NVIDIA A100-SXM4-80GB GPUs on one host; one model worker per GPU.
- vLLM `0.27.1+cu129`, Mooncake Transfer Engine `0.3.14` with its CUDA 12 build, TCP transfer.
- Public `scripts/serve_local.sh` launcher; 4096-token context, 16-token cache blocks, eager execution, prefix caching, sha256 hashes, live ZMQ KV replay.
- Locally cached Qwen2-7B-Instruct checkpoint. This run did not independently requalify its immutable model revision.

## Observed behavior

| Scenario | Observation |
| --- | --- |
| Bounded burst | With `max_inflight=1`, `max_pending=3`, `max_queue_wait_ms=20000`, the scheduler held one handoff and three pending requests. |
| Overflow | One further request returned HTTP 429 without a route record. |
| Pending cancellation | Closing one waiting client reduced pending depth from three to two; its terminal record was `cancelled`, without a worker assignment. |
| Replacement and FIFO | A replacement request was admitted. The original request and three remaining queued requests completed in order. |
| Shared-prefix wait | With a separate, subsequently started gateway configuration (`max_inflight=4`, `max_pending=8`, `prefix_wait_ms=2000`, 100 ms polling), a 2307-token request waited on an existing owner of the same prefix. The first gateway had no active traffic. |
| Authoritative wakeup | The shared request dispatched after approximately 242 ms with `prefix_wait=cache_observed`; its selected candidate credited 2304 resident tokens, leaving the final incomplete block to compute. |
| Cleanup | Accepted, pending and handoff counts returned to zero. The owned container was removed; selected GPUs returned to their initial 0 MiB usage. The existing process on another GPU was unchanged. |

The buffered responses contained nonempty text and reported the requested output lengths. Usage came from the decoder. Route overlap came from the gateway's authoritative KV inventory; it is not a directly sampled prefiller cache-hit count. Python's upstream `resource_tracker` emitted a semaphore warning per worker during shutdown; container and GPU cleanup were checked separately.

## Reproduce the behavior

Use the [scheduling guide](../scheduling.md) with the qualified vLLM/Mooncake environment and a local Qwen2-7B checkpoint. Set the burst limits above, send one 256-output-token completion with `ignore_eos=true`, then three concurrent 128-output-token completions. Inspect `/admin/scheduler`, submit the overflow request, close one queued client and submit a replacement. Keep the worker model/runtime and gateway log with the result.

After all requests finish, restart the gateway with the prefix configuration recorded in the JSON and `max_queue_wait_ms=10000`. Submit a long cold tokenized prompt twice while the first request remains active. Correlate the second request's route with KV residency, prefix-wait outcome and terminal queue duration. To exercise the general client path, use `examples/burst_client.py`; it records all outcomes without retries. Exact wait duration depends on prompt shape, GPU load and event timing.

This small functional run establishes admission, cancellation and event-driven dispatch through the real stack. It does not demonstrate a throughput, TTFT or SLO improvement. The prefix wait is a configured policy budget; automatic wait-versus-recompute optimization and sustained-load qualification remain open.
