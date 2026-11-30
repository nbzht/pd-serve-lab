# PD Serve Lab roadmap

The project studies how routing, cache locality, KV movement and worker queues affect TTFT, TPOT and SLO goodput in disaggregated serving. Keep identical workloads and SLOs between comparisons and change one parameter at a time.

| Milestone | Scope | Acceptance check |
| --- | --- | --- |
| 0.1, replay baseline | Deterministic replay, three routing policies, GPU/host prefix LRU, one shared KV link, stage timelines and Trace SLO export | Run the bundled experiment from a fresh checkout, reproduce the documented comparison, and pass the hand-calculated queue and cache tests. |
| 0.2, experiment harness | Run baseline and candidate manifests, export vLLM timed traces, ingest detailed vLLM benchmark results and PD stage events, and publish reproducible reports with regression gates. | Reproduce both bundled experiments. Verify artifact hashes and test duplicate, missing and out-of-order events, missing stage measurements and a failed regression gate. |
| 0.3, KV transfer and offload | Track queue wait, bytes, copy time and cache tier. Compare transfer bandwidth, staging buffers and host spill/restore. Add one documented backend experiment, starting with an available vLLM connector. | Hold model, arrival trace and SLO fixed. Verify bytes against model geometry and captured events. Report measured versus modeled timings with the engine version and hardware. |
| 0.4, router and load balancing | Build an event-driven placement policy with per-tier block reuse, load freshness and snapshot recovery. Connect live inventory events and compare against least-load routing under hot-prefix, burst and uneven-worker traffic. | Replay identical workloads across policies. Verify eligibility across eviction, restart and event loss. Report TTFT, TPOT, goodput, stage queue tails and per-worker skew. |
| Live routing baseline | Record 1P1D connectivity and a 2P1D policy comparison through vLLM and Mooncake. | Verify prefiller dispatch against worker-local counters and handoff against decoder counters. Publish versions, commands and raw evidence. |
| Load and recovery | Feed real per-worker load into 2P1D placement and exercise publisher restart and temporary loss. | Hold the model and workload fixed. Show that a saturated warm prefiller can lose to a cold one. Verify that requests avoid a fenced worker until its inventory is restored. |
| Concurrent serving | Correlate prefill, KV transfer and decode through shared request IDs under repeated prefixes and mixed arrival rates. | Publish multiple repetitions with TTFT, TPOT, goodput, worker skew, transfer bytes and failure counts. Specify clock alignment and stage coverage. |
| Cache tiers and transfer backends | Measure host/remote lookups, restore and transfer costs on a second backend after the first path is stable. | Hold the offered load and SLO fixed. Check byte accounting and report where cache reuse is slower than recomputing. |

The [recorded 2P1D run](docs/results/mooncake-2p1d-a100.md) uses isolated workers with equal load. It establishes policy dispatch, local prefix reuse and the decode handoff. The [separate 1P1D procedure](docs/mooncake-1p1d.md) gates on Mooncake transfer bytes and counts.

The [placement guide](docs/placement.md) tracks the integration boundaries for Dynamo-style routing, LMCache storage lookups and Mooncake transfer experiments.
