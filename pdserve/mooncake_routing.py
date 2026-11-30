"""Compare prefill placement with two vLLM workers and a shared Mooncake decoder."""

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
import os
from pathlib import Path
from time import monotonic, sleep
from urllib.parse import urlsplit

from .mooncake_smoke import completion, prefix_hashes, read_metrics
from .placement import PlacementRouter
from .vllm_kv import ReplayClient, VllmKvFeed


LOCAL_QUERIES = "vllm:prefix_cache_queries_total"
LOCAL_HITS = "vllm:prefix_cache_hits_total"
EXTERNAL_HITS = "vllm:external_prefix_cache_hits_total"
VLLM_RELEASES = ("0.34.0", "0.27.1")


@dataclass(frozen=True)
class Prefiller:
    url: str
    replay: str
    proxy: str


def base_url(value):
    parsed = urlsplit(value)
    if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username is not None
            or parsed.query or parsed.fragment):
        raise ValueError("expected a base HTTP URL without credentials, query, or fragment")
    return value.rstrip("/")


def wait_until(sample, condition, timeout, phase):
    deadline = monotonic() + timeout
    while True:
        observation = sample()
        if condition(observation):
            return observation
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError(f"{phase}: timed out, last observation: {observation}")
        sleep(min(0.2, remaining))


def counter_delta(before, after):
    result = {
        worker: {name: value - before[worker][name] for name, value in counters.items()}
        for worker, counters in after.items()
    }
    if any(value < 0 for counters in result.values() for value in counters.values()):
        raise ValueError("a per-worker vLLM counter reset during the trial")
    return result


def compare(args):
    if args.vllm_release == "0.27.1" and not os.environ.get("PYTHONHASHSEED", "").isdigit():
        raise ValueError("vLLM 0.27.1 requires the same fixed PYTHONHASHSEED for the workers and probe")
    workers = dict(zip(("p0", "p1"), args.prefiller, strict=True))
    decoder = base_url(args.decode)
    for field in ("url", "proxy", "replay"):
        if len({getattr(worker, field) for worker in workers.values()}) != 2:
            raise ValueError(f"each prefiller needs a distinct {field} endpoint")
    if len({decoder, *(worker.url for worker in workers.values()),
            *(worker.proxy for worker in workers.values())}) != 5:
        raise ValueError("the two workers, two fixed proxies, and decoder must use distinct HTTP endpoints")
    block = args.block_tokens
    timeout = args.timeout
    router = PlacementRouter(max_load_age_us=int(max(timeout, 10) * 1_000_000))
    feeds = {
        name: VllmKvFeed(router, ReplayClient(worker.replay, args.topic, min(timeout, 5)),
                         worker_id=name, namespace=args.model, block_tokens=block)
        for name, worker in workers.items()
    }
    started = monotonic()

    def refresh():
        feeds_at_us = int((monotonic() - started) * 1_000_000)
        return {name: feed.sync(at_us=feeds_at_us, queue_us=0) for name, feed in feeds.items()}

    def counters():
        endpoints = [(name, worker.url, (LOCAL_QUERIES, LOCAL_HITS)) for name, worker in workers.items()]
        endpoints.append(("decode", decoder, (EXTERNAL_HITS,)))
        result = {}
        for name, url, metric_names in endpoints:
            samples = read_metrics(url, min(5, timeout), metric_names)
            if missing := set(metric_names) - samples.keys():
                raise ValueError(f"{name} did not expose required metrics: {', '.join(sorted(missing))}")
            result[name] = samples
        return result

    def observed_dispatch(before, expected, expected_hits, phase):
        other = "p1" if expected == "p0" else "p0"

        def sample():
            delta = counter_delta(before, counters())
            if delta[other][LOCAL_QUERIES] or delta[other][LOCAL_HITS]:
                raise ValueError(f"{phase}: unexpected prefill traffic on {other}")
            if delta[expected][LOCAL_HITS] > expected_hits:
                raise ValueError(f"{phase}: observed extra local cache hits on {expected}")
            return delta

        return wait_until(
            sample,
            lambda delta: (delta[expected][LOCAL_QUERIES] > 0
                           and delta[expected][LOCAL_HITS] == expected_hits
                           and delta["decode"][EXTERNAL_HITS] > 0),
            timeout, phase,
        )

    trials = {}
    for policy, token_base in (("load-only", 100), ("kv-aware", 120)):
        # Distinct token families make both trials cold at the start.
        prime = [token_base + index % 8 for index in range(block * 3 + 1)]
        prompt = prime + [token_base + 8] * (block * 2)
        hashes = prefix_hashes(prompt, block, release=args.vllm_release)

        def placement():
            publishers = refresh()
            request = {
                "request_id": policy, "namespace": args.model, "block_tokens": block,
                "prompt_tokens": len(prompt), "prefix": hashes,
                "at_us": int((monotonic() - started) * 1_000_000),
            }
            decision = router.route(request)
            if len(decision["candidates"]) != 2:
                raise RuntimeError(f"both prefills must be eligible: {decision['excluded']}")
            reuse = {candidate["worker_id"]: candidate["reused_tokens"]["gpu"]
                     for candidate in decision["candidates"]}
            return publishers, request, reuse

        _, _, cold = placement()
        if any(cold.values()):
            raise ValueError(f"{policy}: the trial prompt must start cold on both prefills")
        before = counters()
        primed = completion(workers["p1"].proxy, args.model, prime, timeout)
        prime_delta = observed_dispatch(before, "p1", 0, f"{policy} prime")
        publishers, request, reuse = wait_until(
            placement, lambda state: state[2] == {"p0": 0, "p1": 3 * block},
            timeout, f"{policy} KV replay",
        )
        decision = router.route(request, policy=policy)
        selected = decision["worker_id"]
        expected = "p0" if policy == "load-only" else "p1"
        if selected != expected:
            raise RuntimeError(f"{policy}: expected {expected} but routed to {selected}")
        before = counters()
        response = completion(workers[selected].proxy, args.model, prompt, timeout)
        sent = observed_dispatch(before, selected, reuse[selected], f"{policy} dispatch")
        trials[policy] = {"publishers": publishers, "resident_prefix_tokens": reuse,
                          "decision": decision, "prime_response": primed, "prime_counter_delta": prime_delta,
                          "response": response, "counter_delta": sent}

    return {"schema_version": 1, "source": "vllm-mooncake-2p1d", "vllm_version": version("vllm"),
            "model": args.model, "block_tokens": block, "trials": trials}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prefiller", nargs=3, action="append", required=True, metavar=("HTTP", "REPLAY", "PROXY"),
                        help="repeat twice in p0, p1 order; each proxy must be pinned to that prefiller and shared decoder")
    parser.add_argument("--decode", required=True, help="base HTTP URL of the shared decoder")
    parser.add_argument("--model", required=True)
    parser.add_argument("--topic", default="pd-kv")
    parser.add_argument("--block-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--vllm-release", choices=VLLM_RELEASES, default=VLLM_RELEASES[0])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if len(args.prefiller) != 2:
        parser.error("supply exactly two --prefiller entries")
    if args.block_tokens < 1 or not 0 < args.timeout < float("inf"):
        parser.error("block tokens and timeout must be positive and finite")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        args.prefiller = [Prefiller(base_url(url), replay, base_url(proxy)) for url, replay, proxy in args.prefiller]
        evidence = compare(args)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(evidence, output, indent=2)
            output.write("\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(args.output)


if __name__ == "__main__":
    main()
