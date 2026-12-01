# Measured prefill costs

The gateway can replace its fixed per-token service cost with a measured, per-worker cost surface. It takes **uncached token count and cached context length** as separate inputs: processing a short suffix against a long prefix still requires attention over that context. The selected cost also enters the worker's pending-work reservation, so the next arrival sees the work just assigned.

This feature ships a collector and live routing integration. It has protocol and routing validation with synthetic workers; no realistic-model prediction accuracy or TTFT improvement has been established yet. It is opt-in. The default remains the static policy.

## Collect on dedicated prefills

Use the already running vLLM **0.27.1** prefills from the gateway configuration. Start them with `--enable-prompt-tokens-details` in addition to the prefix-cache and Mooncake settings in [the gateway guide](gateway.md). Use a dense, single-cache-group model. All profiling requests are ordinary one-output-token completions without remote transfer parameters; a decoder is not used for collection. A decoder entry is still required by the shared gateway configuration.

Stop admission to this exclusive worker pool and let existing requests finish. Run the collector from the gateway's host/network path. It checks idle gauges and engine identity around each sample, but cannot lock out other clients. Idle snapshots alone cannot prove there was no competing request between polls. Do not collect against a shared serving pool. It does not reset the global prefix cache or stop any worker; its salted prompts occupy ordinary evictable cache space.

```sh
# Put representative, non-sensitive text in calibration.txt.
pdserve profile-prefill --config deployment/gateway.json \
  --prompt-file calibration.txt \
  --uncached-tokens 1,128,512,2048,8192 \
  --cached-tokens 0,1024,4096,16384 \
  --repeats 5 --output deployment/prefill-cost.json
```

Choose axes that cover the intended request shapes and fit both `max_prompt_tokens` and the actual worker's context limit. Cached counts must be multiples of the configured block size; uncached counts must be positive. Include zero cached tokens and sufficiently large uncached lengths if cold recomputation is an expected candidate. The default grid has 20 cells per worker. Each cell discards one warmup and records five samples; warm cells also require a priming request per repetition. Collection can therefore take substantial time on long contexts.

The collector tokenizes the supplied text using each worker, repeats its valid token IDs to reach each requested length, and uses a fresh cache salt per repetition. A warm sample first primes exactly the desired full blocks; its next token differs from the measured suffix. Every response must report matching prompt/output usage and the **actual** expected cached-token count. Missing usage, unexpected hits, a busy worker or an engine change aborts collection without publishing a profile. Output files are never overwritten. The artifact contains token counts, raw timing samples, model/version/block identity, worker/engine IDs and creation time; it omits prompts, token IDs, generated text, origins and credentials.

The measured interval runs from HTTP dispatch through the complete response, including network, server overhead, prefill and one output token. It excludes PD transfer and decode and is **not pure GPU time**. Repeated-token inputs are calibration probes, not a representative language workload; qualify predictions on held-out natural prompts before adopting them for a deployment.

## Enable the profile

Add these fields to the gateway JSON:

```json
{
  "cost_profile": "prefill-cost.json",
  "cost_profile_max_age_s": 86400
}
```

The path is relative to the configuration file, not the shell's working directory. Mount both files when using the container. Validate and restart the gateway; leave the profiled workers running so their engine IDs remain valid:

```sh
pdserve serve --config deployment/gateway.json --check
pdserve serve --config deployment/gateway.json
```

Malformed grids, model/version/block mismatch and unreadable files fail startup. Collection currently supports only the inspected 0.27.1 protocol; accepting a backend version in the gateway does not qualify its profiling API. Worker restart invalidates that worker's measurements. Reprofile after a runtime, model, hardware, scheduler or network-path change; an engine ID does not detect every environmental change.

## How decisions change

1. Build the same healthy, fresh, capacity-eligible candidate set and contiguous KV-prefix overlap as the static router.
2. For each candidate, bilinearly interpolate the **median** HTTP duration on its grid of uncached tokens and cached tokens. Exact grid coordinates use their recorded sample median. There is no extrapolation.
3. Add the larger of profiled pending work and the existing observed-request-count floor (`observed_requests * queue_us_per_request`). Rank by total predicted microseconds, breaking ties by worker ID. This floor is still a heuristic; the new feature does not model continuous batching or execution progress.
4. Atomically reserve both the static and, when covered, profiled service costs on the selected worker. Release both on prefill completion or terminal cleanup. P/D handoff ownership remains separate and survives prefill completion until the entire request closes.

For example, with **illustrative** costs of 2 ms for a warm worker and 5 ms to recompute elsewhere, three arriving requests see scores of 2, 4 and 6 ms on the warm worker. The third goes to the idle worker at 5 ms. This describes the accounting rule, not a measured GPU speedup; real batching may execute several requests together.

If any eligible worker lacks a usable profile, the **entire decision** uses the original static scores. It keeps all otherwise eligible workers and avoids comparing measured durations against a different worker's guessed service cost. Reasons include `worker_not_profiled`, `engine_changed`, `profile_expired`, `profile_from_future`, `outside_profile_grid` and `unprofiled_pending_work`. Pending work whose shape was outside the profile prevents profiled ranking until it finishes. Static and profiled reservation ledgers are separate, so fallback never inherits a partially converted queue. With `load-only`, cache overlap remains disabled, including for profile lookup.

Route logs include `cost_model`, `cost_fallback`, and `cost_profile_id` (SHA-256 of the normalized profile JSON). Profile candidates contain `prefill_us`, `queue_us`, `predicted_us`, `static_prefill_us`, `static_cold_prefill_us`, and interpolated `sample_min_us` / `sample_max_us`. The sample range describes observed variability, **not** a confidence interval or error bound. Static candidates retain the existing `cold_prefill_us` field. `/admin/workers` and `pdserve_prefill_profile_reserved_seconds` expose the profiled ledger; `unprofiled_pending` counts unfinished prefills without a profile estimate. The existing `reserved_prefill_us` and its metric retain their static meaning.

## Qualification still required

Use one immutable model revision, runtime, scheduler configuration and deployment manifest. Compare static and profiled decisions on identical held-out hot-prefix bursts, mixed contexts and cold traffic. Measure client TTFT, SLO goodput, errors and prediction error by region. Include saturation and cache churn. Do not adapt on ordinary end-to-end request durations: queueing, transfer and decode would contaminate the prefill service label. Existing `gateway-report` observations are useful diagnostics, not a replacement for that experiment.

The design follows established duration-based routing ideas; it does not claim a new algorithm. See [the upstream review](research/2026-12-01-prefill-cost.md) for the inspected contracts and adoption decisions.
