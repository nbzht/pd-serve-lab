# Independent gateway on A100: 2P1D

This is a functional check of the long-running gateway and its Mooncake handoff. The client connected to one gateway URL. No upstream proxy was used in the request path.

The final run used source commit [`f64e514`](https://github.com/nbzht/pd-serve-lab/commit/f64e514cbcb71b7c619f166bcffe897075804729). The evidence records SHA-256 hashes for the gateway, routing, event bridge and launch scripts; each hash was checked against that commit's Git blob. All 46 CPU tests passed on Windows and again inside the Linux vLLM image before the GPU check. The installed wheel entry point and both reference experiments also passed locally.

## Runtime

| Item | Value |
| --- | --- |
| Topology | Two prefills, one decoder, one gateway process, single host |
| GPU | Three NVIDIA A100-SXM4-80GB |
| vLLM | 0.27.1+cu129 |
| Image | `vllm/vllm-openai:v0.27.1-cu129-ubuntu2404` |
| Image digest | `sha256:0e1ee52750c67718a596ba63176034aa18b439c4a69896ac5a0a8393919aa4df` |
| Mooncake | 0.3.14, CUDA 12 build, TCP |
| NVIDIA driver | 580.178.04 |
| Model | Local two-layer random Llama fixture, vocabulary 256, hidden size 128 |
| Execution | Eager, 16-token blocks, SHA-256 cache hashes, fixed hash seed 0 |
| Memory setting | `gpu_memory_utilization=0.12` per worker |
| Gateway admission | Four concurrent requests |

The image's CUDA 13 Mooncake package was overridden with the CUDA 12 build in the test environment. Match the installed connector binary to the actual CUDA runtime. The model had been created by `scripts/mooncake_fixture.py`.

Gateway dependency versions are recorded in the JSON evidence. The standalone Dockerfile is a separate delivery artifact. Its build on the GPU host was blocked while resolving `python:3.12-slim`, because the image service returned HTML instead of image metadata. Subsequent [GitHub CI on `fb2e75a`](https://github.com/nbzht/pd-serve-lab/actions/runs/46377022688) successfully built that standalone image and ran its installed CLI configuration check as the non-root container user. Both Python 3.10 and 3.12 jobs also passed the CPU suite, package builds and reference experiments. The GPU handoff evidence above still refers to the qualified vLLM-container environment.

## Observations

1. Drain `p0`, prime `p1` through the gateway, then resume `p0`. Wait for the gateway to observe at least three resident prefix blocks on `p1`.
2. Send an 81-token prompt sharing the first 48 tokens. The gateway selects `p1`. Its local prefix-hit counter increases by **48**, its query counter by **81**, and `p0` receives no prefill traffic. The decoder external-prefix-hit counter increases by **33**. These are separate worker counters, not quantities to add together.
3. Compare gateway block identities with this installed vLLM implementation: exact match.
4. Complete both a text prompt and an SSE request ending in `[DONE]`.
5. Submit eight concurrent requests with a gateway budget of four. Four complete with HTTP 200 and four receive HTTP 429. Accepted work splits evenly across `p0` and `p1`. All three worker reservation counts return to zero.
6. Drain both prefills. Readiness and inference return 503. Resume `p1`; the next request completes through it.
7. Stop the launcher. Its worker processes exit, and the three selected GPUs return to their initial idle memory use.

The machine-readable [evidence](gateway-2p1d-a100.json) is produced by `python -m pdserve.gateway_probe`. That file contains functional assertions and worker counter deltas. The 200/429 split is specific to this run's timing; future runs must respect capacity but need not produce the same split.

## Reproduce

```sh
python scripts/mooncake_fixture.py /tmp/pdserve-model
PD_VLLM_RELEASE=0.27.1 PD_GPU_MEMORY_UTILIZATION=0.12 \
  bash scripts/gateway_smoke.sh /tmp/pdserve-model /tmp/pdserve-gateway-run 0 1 2
```

See [the gateway guide](../gateway.md) for installation and worker requirements. Use a new output directory and reserved GPUs. This result verifies the control flow, selected-worker cache hits, connector use and admission behavior. It does not establish production throughput, model quality, multi-host transfer reliability, acknowledged backend cancellation or long-duration stability.
