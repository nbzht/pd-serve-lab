"""Run a PD-serving experiment and export a Trace SLO-compatible timeline."""

import argparse
import json
from pathlib import Path
import sys

from .experiment import write_experiment
from .model import ROUTERS, load_cluster, load_workload
from .placement import PLACEMENT_POLICIES, replay_placement
from .simulator import replay, summarize
from .vllm import timed_trace


def simulate(argv):
    parser = argparse.ArgumentParser(description=__doc__, epilog="Use 'experiment' to compare runs, "
                                     "'vllm-export' to prepare a load test, or 'route' to replay worker updates.")
    parser.add_argument("cluster", type=Path, help="cluster parameters as JSON")
    parser.add_argument("workload", type=Path, help="request arrivals and token counts as JSONL")
    parser.add_argument("--router", choices=ROUTERS, default="cache-aware")
    parser.add_argument("--trace", type=Path, required=True, help="new output path for completed requests")
    args = parser.parse_args(argv)

    try:
        cluster = load_cluster(args.cluster)
        rows = replay(cluster, load_workload(args.workload), args.router)
        with args.trace.open("x", encoding="utf-8", newline="\n") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summarize(rows, cluster, args.router), indent=2))
    return 0


def experiment(argv):
    parser = argparse.ArgumentParser(prog="python -m pdserve experiment",
                                     description="Run an experiment and check candidate regressions.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--out-dir", type=Path, required=True, help="new report bundle directory")
    args = parser.parse_args(argv)
    try:
        report = write_experiment(args.manifest, args.out_dir)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{args.out_dir / 'report.md'} (gates: {report['gate_status']})")
    return int(report["gate_status"] == "fail")


def vllm_export(argv):
    parser = argparse.ArgumentParser(prog="python -m pdserve vllm-export",
                                     description="Export a workload for vLLM bench serve --dataset-name timed_trace.")
    parser.add_argument("workload", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-tokens", type=int, default=16)
    args = parser.parse_args(argv)
    try:
        entries = list(timed_trace(load_workload(args.workload), args.chunk_tokens))
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            for row in entries:
                output.write(json.dumps(row) + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{args.output} ({len(entries)} requests, {args.chunk_tokens} tokens per chunk, timestamps in us)")
    return 0


def route(argv):
    parser = argparse.ArgumentParser(prog="python -m pdserve route",
                                     description="Replay KV inventories, worker updates and prefill decisions.")
    parser.add_argument("events", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new JSONL decision file")
    parser.add_argument("--max-load-age-us", type=int, default=1_000_000)
    parser.add_argument("--policy", choices=PLACEMENT_POLICIES, default="kv-aware")
    args = parser.parse_args(argv)
    try:
        decisions = replay_placement(args.events.read_text(encoding="utf-8-sig"), args.events,
                                     args.max_load_age_us, args.policy)
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            for decision in decisions:
                output.write(json.dumps(decision) + "\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    placed = sum(decision["worker_id"] is not None for decision in decisions)
    print(f"{args.output} ({placed}/{len(decisions)} requests placed)")
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "serve":
        return serve(argv[1:])
    if argv and argv[0] == "gateway-report":
        return gateway_report(argv[1:])
    if argv and argv[0] == "profile-prefill":
        from .gateway.profile import main as profile_prefill
        return profile_prefill(argv[1:])
    if argv and argv[0] == "experiment":
        return experiment(argv[1:])
    if argv and argv[0] == "vllm-export":
        return vllm_export(argv[1:])
    if argv and argv[0] == "route":
        return route(argv[1:])
    return simulate(argv)


def gateway_report(argv):
    from .gateway_report import write_gateway_report
    parser = argparse.ArgumentParser(prog="pdserve gateway-report",
                                     description="Summarize gateway request_end logs and measurement coverage.")
    parser.add_argument("log", type=Path)
    parser.add_argument("--output", type=Path, required=True, help="new JSON report path")
    args = parser.parse_args(argv)
    try:
        report = write_gateway_report(args.log, args.output)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(f"{args.output} ({report['requests']} terminal observations, "
          f"{report['gateway_first_content']['samples']} successful first-content samples)")
    return 0


def serve(argv):
    parser = argparse.ArgumentParser(prog="pdserve serve", description="Serve requests through a Mooncake P/D pool.")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--check", action="store_true", help="validate configuration without starting a server")
    args = parser.parse_args(argv)
    try:
        import logging
        import uvicorn
        from .gateway.app import create_app
        from .gateway.config import GatewayConfig
        config = GatewayConfig.load(args.config)
        app = create_app(config)
    except ImportError as exc:
        parser.error(f"install gateway dependencies with pip install '.[serve]': {exc}")
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    if args.check:
        print("Gateway configuration valid")
        return 0
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    uvicorn.run(app, host=config.host, port=config.port, workers=1, timeout_graceful_shutdown=15,
                limit_concurrency=config.max_inflight + 64)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
