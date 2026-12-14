# Replace a worker while requests are running

A gateway can add, replace or withdraw prefill and decode workers online. An operator edits a local desired topology and applies it with an authenticated HTTP request. Start the new vLLM process and its connector before requesting the change. Keep the old process alive until the gateway releases its last request.

## Start with editable membership

In `gateway.json`, move the existing `prefills` and `decodes` arrays into a separate file. Configure the path relative to the gateway config and set an admin key.

```json
{"model":"example-model","topology_file":"workers.json","admin_api_key_env":"PDSERVE_ADMIN_KEY"}
```

`workers.json` holds the full desired membership for this gateway.

```json
{
  "prefills": [{"id":"p0","url":"http://prefill-blue:8000","bootstrap":"http://prefill-blue:8998"}],
  "decodes": [{"id":"d0","url":"http://decode:8000"}]
}
```

Each entry supports the same worker settings as the inline config, including `max_inflight` and a prefiller's `kv_replay`. Use a distinct set of HTTP, bootstrap and replay endpoints for each physical worker. Include `kv_replay` for cache affinity. After startup, file edits take effect when an administrator applies them. Existing inline configurations keep their existing drain and resume APIs.

Alternatively, set `PDSERVE_DYNAMIC_WORKERS=1` and `PDSERVE_ADMIN_KEY` when invoking `scripts/serve_local.sh`. It generates both files in the new run directory. In a container, mount the **directory** containing the files so that a file replaced by rename is visible inside the container.

## Apply a rollout

1. Start a compatible prefiller at a distinct address. Keep the logical ID `p0` in the desired topology and point its HTTP, bootstrap and optional KV replay addresses to the new instance. To scale out, add an entry with a new ID. To scale in, omit the retiring entry.
2. Write the complete JSON to a temporary file in the same directory, then rename it over `workers.json`. Keep a copy of the previous file for rollback.
3. Apply the desired membership and read both the active and retiring generations.

```sh
curl --fail-with-body -X POST http://127.0.0.1:8000/admin/topology/reconcile \
  -H "Authorization: Bearer $PDSERVE_ADMIN_KEY"
curl -fsS http://127.0.0.1:8000/admin/workers \
  -H "Authorization: Bearer $PDSERVE_ADMIN_KEY"
```

The apply response contains a topology `revision` plus `activated` and `withdrawn` ID/generation pairs. A repeat apply of the same membership returns empty change lists. The admin endpoint reads its configured file. Protect write access to that directory as part of the gateway's administrative boundary.

4. After a successful apply, new requests use the new membership. Look up the **withdrawn generation** in the inventory's `retired` array. Once it disappears, the gateway has released both its tokenization calls and its P/D handoffs for that generation. Follow the backend's own shutdown procedure before reclaiming GPU or connector resources. The launcher still supervises its own child processes as a group.

`X-PD-Prefill-Generation` and `X-PD-Decode-Generation` on successful HTTP responses identify the concrete gateway registrations. Route records carry the same identifiers. The logical worker ID can stay the same across a rollout. The engine epoch tracks a different event, a bootstrap engine change within one registration.

To drain before reusing an address, read the current generation and send `POST /admin/workers/p0/drain?generation=<generation>`. Wait for both `inflight` and `tokenizing` to reach zero. A stale generation returns 409. An unchanged entry preserves its drain state during other topology changes. New registrations and gateway restarts start with fresh observations and drain state.

## What can fail

| Result | Effect and recovery |
| --- | --- |
| 401 or 404 | Supply the configured admin bearer key. Unconfigured admin access is disabled. |
| 422 | The desired file is missing, unreadable, oversized or invalid. Fix the file and apply again. |
| 503 during candidate validation | Check candidate health, model ID, vLLM release, load metrics and the prefiller's single-rank Mooncake bootstrap. Fix or roll back the desired file. |
| 409 | Another apply is running, the file changed during the probe, online topology is disabled, a generation guard is stale, or a requested endpoint/engine is still owned. Read the inventory before retrying. |

Validation probes every new or modified worker while the existing pool handles requests. The gateway publishes all membership changes in one event-loop turn. On a rejected apply, the active revision continues serving. **The file on disk is also the startup configuration.** Restore the last working file before restarting if the attempted rollout failed. Readiness after startup depends on fresh backend probes. Empty role arrays intentionally withdraw that capacity and make the gateway unready.

Compatibility checks cover the advertised model, version, metrics and prefiller bootstrap identity. The deployment supplies matching weights, tokenizer, role and connector settings. An unavailable cache replay disables affinity for that worker. Each registration owns its KV feed, cache inventory and reservations. An old lease keeps the concrete worker and bootstrap engine it acquired. Pending requests choose from the current pool at dispatch.

For a repeatable real-model exercise, start a dedicated, idle 2P1D local launcher with dynamic workers, allow at least 256 output tokens, then run:

```sh
python scripts/worker_rollout_smoke.py runs/dev
```

The script edits that run's topology, checks candidate rejection, moves a logical prefiller while a request is in flight, verifies both response generations and restores the original membership. Reserve the pool for this exercise.

On 2026-12-14 this exercise ran on three A100-SXM4-80GB GPUs serving Qwen2-7B-Instruct with vLLM 0.27.1 and Mooncake 0.3.14. The old registration finished 256 output tokens while its replacement served a 12-token request under the same logical ID. The rejected bootstrap probe returned 503. The final topology matched its starting revision and all three selected GPUs returned to their initial 0 MiB. [Run record](results/worker-rollout-qwen2-7b-a100.json)

## Upstream review on 2026-12-14

Dynamo's v1.7.0 guide describes removing an endpoint from discovery before letting owned requests finish. This gateway applies that ordering at its HTTP and Mooncake handoff boundary. The compatibility probe and data path reuse the existing vLLM and Mooncake adapters. The shipped path assumes one gateway process and no request migration. [Dynamo graceful shutdown](https://docs.nvidia.com/dynamo/v1.7.0/kubernetes/fault-tolerance/graceful-shutdown)

The weekly release check found [vLLM v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0), [Dynamo v1.7.1](https://github.com/ai-dynamo/dynamo/releases/tag/v1.7.1), [Mooncake v0.3.14](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.14), [LMCache v0.5.9](https://github.com/LMCache/LMCache/releases/tag/v0.5.9), [SGLang v1.0.0](https://github.com/sgl-project/sglang/releases/tag/v1.0.0) and [llm-d v1.1.0](https://github.com/llm-d/llm-d/releases/tag/v1.1.0). These are upstream release tags. The project exercises its qualified vLLM 0.27.1 and Mooncake 0.3.14 deployment.
