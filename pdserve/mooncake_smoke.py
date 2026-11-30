"""Verify a running vLLM 1P1D pair through the upstream Mooncake proxy."""

import argparse
from decimal import Decimal, InvalidOperation
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re
from time import monotonic, sleep
from urllib.request import Request, urlopen

from .placement import PlacementRouter
from .vllm_kv import ReplayClient, VllmKvFeed, block_id


BYTES = "vllm:mooncake_bytes_transferred_sum"
TRANSFERS = "vllm:mooncake_bytes_transferred_count"
FAILURES = ("vllm:mooncake_num_failed_transfers_total", "vllm:mooncake_num_failed_recvs_total")
METRIC_SAMPLE = re.compile(r"^([\w:]+)(?:\{.*\})?\s+(\S+)(?:\s+\d+)?$")


def metrics_values(text, names=(BYTES, TRANSFERS, *FAILURES)):
    totals = {}
    for line in text.splitlines():
        match = METRIC_SAMPLE.fullmatch(line)
        if match and match[1] in names:
            try:
                value = Decimal(match[2])
            except InvalidOperation as exc:
                raise ValueError(f"invalid counter {match[1]}") from exc
            if not value.is_finite() or value < 0 or value != value.to_integral_value():
                raise ValueError(f"invalid counter {match[1]}")
            totals[match[1]] = totals.get(match[1], 0) + int(value)
    return totals


def read_metrics(url, timeout, names=(BYTES, TRANSFERS, *FAILURES)):
    with urlopen(f"{url.rstrip('/')}/metrics", timeout=timeout) as response:
        return metrics_values(response.read().decode("utf-8"), names)


def transfer_delta(before, after):
    result = {}
    for metric in (BYTES, TRANSFERS, *FAILURES):
        delta = after.get(metric, 0) - before.get(metric, 0)
        if delta < 0:
            raise ValueError(f"Mooncake counter {metric} reset during the smoke")
        result[metric] = delta
    return result


def fetch_metrics(prefill_url, decode_url, timeout):
    totals = {}
    for url in (prefill_url, decode_url):
        samples = read_metrics(url, timeout)
        for metric, value in samples.items():
            totals[metric] = totals.get(metric, 0) + value
    return totals


def completion(proxy_url, model, tokens, timeout):
    body = {"model": model, "prompt": tokens, "temperature": 0, "max_tokens": 4,
            "stream": False, "ignore_eos": True}
    request = Request(f"{proxy_url.rstrip('/')}/v1/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        result = json.load(response)
    usage = result.get("usage") if isinstance(result, dict) else None
    if not isinstance(usage, dict):
        raise ValueError("proxy response did not contain token usage")
    output = usage.get("completion_tokens")
    if usage.get("prompt_tokens") != len(tokens) or type(output) is not int or output < 1:
        raise ValueError("proxy response did not contain matching prompt and completion token usage")
    return {"prompt_tokens": len(tokens), "output_tokens": output}


def prefix_hashes(tokens, block_tokens, *, release="0.34.0"):
    try:
        if version("vllm").split("+", 1)[0] != release:
            raise RuntimeError(f"the probe expects vLLM v{release}")
        from vllm.utils.hashing import sha256 as vllm_sha256
        from vllm.v1.core.kv_cache_utils import hash_block_tokens, init_none_hash
    except (ImportError, PackageNotFoundError) as exc:
        raise RuntimeError("run the smoke in the pinned vLLM environment") from exc
    init_none_hash(vllm_sha256)
    parent = None
    hashes = []
    for start in range(0, len(tokens) - block_tokens + 1, block_tokens):
        parent = hash_block_tokens(vllm_sha256, parent, tokens[start:start + block_tokens])
        hashes.append(block_id(parent))
    return hashes


def smoke(args):
    block = args.block_tokens
    start = monotonic()
    time_us = lambda: int((monotonic() - start) * 1_000_000)
    router = PlacementRouter(max_load_age_us=10_000_000)
    client = ReplayClient(args.kv_replay, args.topic, min(args.timeout, 5))
    feed = VllmKvFeed(router, client, worker_id="prefill", namespace=args.model, block_tokens=block)
    first = [100 + index % 8 for index in range(block * 3 + 1)]
    second = first + [119] * (block * 2)
    hashes = prefix_hashes(second, block)

    def route(request_id, prompt):
        evidence = feed.sync(at_us=time_us(), queue_us=0)
        decision = router.route({"request_id": request_id, "namespace": args.model, "block_tokens": block,
                                 "prompt_tokens": len(prompt), "prefix": hashes[:len(prompt) // block],
                                 "at_us": time_us()})
        if decision["worker_id"] != "prefill":
            raise RuntimeError("prefill worker was not eligible for the request")
        return {"publisher": evidence, "decision": decision}

    read_metrics = lambda: fetch_metrics(args.prefill, args.decode, args.timeout)
    baseline = read_metrics()
    cold = route("cold", first)
    if cold["decision"]["candidates"][0]["reused_tokens"]["gpu"]:
        raise ValueError("the smoke requires an uncached prefix on a fresh prefiller")
    cold["response"] = completion(args.proxy, args.model, first, args.timeout)

    deadline = monotonic() + args.timeout
    while True:
        warm = route("warm", second)
        gpu_tokens = warm["decision"]["candidates"][0]["reused_tokens"]["gpu"]
        if gpu_tokens >= 2 * block:
            break
        if monotonic() >= deadline:
            raise TimeoutError("warm routing probe did not find the expected vLLM prefix hashes")
        sleep(0.2)
    warm["response"] = completion(args.proxy, args.model, second, args.timeout)

    deadline = monotonic() + args.timeout
    while True:
        transferred = transfer_delta(baseline, read_metrics())
        if any(transferred[metric] for metric in FAILURES):
            raise RuntimeError("Mooncake reported a transfer or receive failure during the smoke")
        if transferred[BYTES] > 0 and transferred[TRANSFERS] > 0:
            break
        if monotonic() >= deadline:
            raise TimeoutError("Mooncake metrics did not show a successful nonempty transfer")
        sleep(0.2)
    return {"source": "live-vllm-mooncake", "model": args.model, "block_tokens": block,
            "cold": cold, "warm": warm, "transfer_delta": transferred}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("proxy", "prefill", "decode", "kv-replay", "model"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--topic", default="pd-kv")
    parser.add_argument("--block-tokens", type=int, default=16)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.block_tokens < 1 or not 0 < args.timeout < float("inf"):
        parser.error("block tokens and timeout must be positive and finite")
    if args.output.exists():
        parser.error(f"output already exists: {args.output}")
    try:
        evidence = smoke(args)
        with args.output.open("x", encoding="utf-8") as output:
            json.dump(evidence, output, indent=2)
            output.write("\n")
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(args.output)


if __name__ == "__main__":
    main()
