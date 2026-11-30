# Contributing to PD Serve Lab

Start with the [gateway contract](docs/gateway.md), [benchmarking guide](docs/benchmarking.md) and [roadmap](ROADMAP.md). Useful contributions include a failure-path regression, backend compatibility fix, or trace fixture exposing a scheduling, cache or measurement edge case. Include the smallest command that reproduces the behavior.

Before opening a pull request, run the suite and both reference experiments from the repository root.

```sh
python -m pip install '.[serve]' build
python -m unittest discover -s tests -v
python -m build
python -m pdserve experiment examples/routing-experiment.json --out-dir runs/check-routing
python -m pdserve experiment examples/interop/experiment.json --out-dir runs/check-interop
```

Use fresh output directories on reruns. When extending an engine adapter, name the upstream release, describe the clock and token-count contract and add a fixture for any new field. When changing a routing policy, keep the workload fixed and report the stage queue, TTFT, TPOT and goodput effects. Include a result where the policy trade-off reverses when practical. For live measurements, record deploy configuration and hardware alongside the result and share a sanitized fixture.

The [live routing probe](docs/mooncake-2p1d.md) checks which prefiller received the request and whether its measured cache hits agree with the routing decision. A published run includes the exact runtime and topology, a reproduction command, and the counters used to support the result. The [A100 result](docs/results/mooncake-2p1d-a100.md) shows the format.

Gateway changes must preserve request ownership across failures: admission, reservation, both backend tasks, the response stream and exactly-once release. Cover the observed failure with a targeted test. Run [the gateway GPU smoke](docs/gateway.md#reproduce-the-gpu-check) when modifying the wire protocol, prefix identity or connector lifecycle. CPU CI is not evidence of GPU or RDMA compatibility.

Keep patches focused on one reviewable behavior. Explain the previous failure, the resulting behavior, the exact upstream version and the checks performed. Reference upstream code and retain its license and notices when adapting it. Never include credentials, private model content or internal infrastructure addresses in fixtures or reports. Contributions are distributed under this repository's Apache-2.0 license.
