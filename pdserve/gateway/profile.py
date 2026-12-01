"""Collect an engine-bound cost grid from dedicated, idle prefill workers."""

import argparse
import asyncio
import itertools
import math
import os
from pathlib import Path
import secrets
import sys
from time import monotonic_ns, time

import httpx

from .backend import Backend
from .config import GatewayConfig
from .cost import CostPoint, CostProfile, WorkerProfile
from .pool import Worker


def token_axis(value):
    try:
        values = [int(part) for part in value.split(",")]
    except ValueError as exc:
        raise argparse.ArgumentTypeError("expected comma-separated integers") from exc
    if not values or min(values) < 0 or len(set(values)) != len(values):
        raise argparse.ArgumentTypeError("token counts must be unique and nonnegative")
    return sorted(values)


async def require_idle(backend, worker, engine=None):
    await backend.poll(worker, True)
    if not worker.healthy or worker.observed_requests:
        raise ValueError(f"{worker.config.id}: profiling requires a healthy, idle, dedicated prefiller")
    if engine is not None and worker.engine_id != engine:
        raise ValueError(f"{worker.config.id}: engine changed during profiling")


async def measure(backend, worker, tokens, cached, salt):
    body = {"model": backend.config.model, "prompt": tokens, "max_tokens": 1,
            "temperature": 0, "stream": False, "ignore_eos": True, "cache_salt": salt}
    # No KV transfer parameters: a normal one-token request on the producer
    # computes local KV and completes without retaining it for a remote decoder.
    start = monotonic_ns()
    response = await backend.client.post(worker.config.url + "/v1/completions", json=body)
    elapsed = max(1, math.ceil((monotonic_ns() - start) / 1000))
    response.raise_for_status()
    result = response.json()
    usage = result.get("usage") if isinstance(result, dict) else None
    details = usage.get("prompt_tokens_details") if isinstance(usage, dict) else None
    hit = details.get("cached_tokens") if isinstance(details, dict) else None
    if (not isinstance(usage, dict) or type(usage.get("prompt_tokens")) is not int
            or usage["prompt_tokens"] != len(tokens) or type(usage.get("completion_tokens")) is not int
            or usage["completion_tokens"] != 1 or type(hit) is not int):
        raise ValueError(f"{worker.config.id}: missing matching token usage; "
                         "start vLLM with --enable-prompt-tokens-details")
    if hit != cached:
        raise ValueError(f"{worker.config.id}: expected {cached} cached tokens, worker reported {hit}")
    return elapsed


async def collect_profile(config, prompt, uncached, cached, repeats, *, transport=None, progress=None):
    if (not uncached or not cached or min(uncached) < 1 or min(cached) < 0
            or len(set(uncached)) != len(uncached) or len(set(cached)) != len(cached)
            or any(n % config.block_tokens for n in cached) or not 3 <= repeats <= 100
            or len(uncached) * len(cached) > 4096
            or max(uncached) + max(cached) > config.max_prompt_tokens):
        raise ValueError("invalid profile grid: require positive uncached tokens, block-aligned cached "
                         "tokens, 3..100 repeats and lengths within max_prompt_tokens")
    if config.vllm_release != "0.27.1":
        raise ValueError("profile collection currently supports the inspected vLLM 0.27.1 contract")
    key = os.environ[config.backend_api_key_env] if config.backend_api_key_env else None
    if key == "":
        raise ValueError("configured backend API key is empty")
    headers = {"Authorization": "Bearer " + key} if key else {}
    profiles = []
    async with httpx.AsyncClient(headers=headers, transport=transport, trust_env=False,
                                 timeout=config.request_timeout_s) as client:
        backend = Backend(config, client)
        for worker_config in config.prefills:
            # Profile collection does not consume or reset the gateway's KV feed.
            worker = Worker(worker_config.model_copy(update={"kv_replay": None}))
            await require_idle(backend, worker)
            engine = worker.engine_id
            seed = await backend.tokenize(worker, prompt)
            if len(set(seed)) < 2:
                raise ValueError("profile prompt must tokenize to at least two distinct token IDs")
            points = []
            for hits, misses in itertools.product(sorted(cached), sorted(uncached)):
                tokens = (seed * ((hits + misses + len(seed) - 1) // len(seed)))[:hits + misses]
                samples = []
                # Each cell gets a discarded warmup and independent cache salts;
                # repeated measurements must not accidentally become full hits.
                for repetition in range(repeats + 1):
                    await require_idle(backend, worker, engine)
                    salt = secrets.token_urlsafe(32)
                    if hits:
                        different = next(t for t in seed if t != tokens[hits])
                        await measure(backend, worker, tokens[:hits] + [different], 0, salt)
                        await require_idle(backend, worker, engine)
                    duration = await measure(backend, worker, tokens, hits, salt)
                    await require_idle(backend, worker, engine)
                    if repetition:
                        samples.append(duration)
                points.append(CostPoint(uncached_tokens=misses, cached_tokens=hits, samples_us=samples))
                if progress:
                    progress(worker.config.id, misses, hits)
            profiles.append(WorkerProfile(worker_id=worker.config.id, engine_id=engine, points=points))
    return CostProfile(model=config.model, vllm_release=config.vllm_release, block_tokens=config.block_tokens,
                       created_unix_s=time(), workers=profiles)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="pdserve profile-prefill", description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True, help="representative UTF-8 text for valid token IDs")
    parser.add_argument("--uncached-tokens", type=token_axis, default=[1, 128, 512, 2048, 8192])
    parser.add_argument("--cached-tokens", type=token_axis, default=[0, 1024, 4096, 16384])
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True, help="new profile JSON; never overwrites")
    args = parser.parse_args(argv)
    try:
        if args.output.exists():
            raise ValueError(f"output already exists: {args.output}")
        config = GatewayConfig.load(args.config)
        prompt = args.prompt_file.read_text(encoding="utf-8-sig")
        if not prompt.strip():
            raise ValueError("prompt file must contain text")

        def progress(worker, misses, hits):
            print(f"{worker}: uncached={misses}, cached={hits}", file=sys.stderr, flush=True)

        result = asyncio.run(collect_profile(config, prompt, args.uncached_tokens, args.cached_tokens,
                                             args.repeats, progress=progress))
        with args.output.open("x", encoding="utf-8", newline="\n") as output:
            output.write(result.model_dump_json(indent=2) + "\n")
    except (ValueError, OSError, KeyError, httpx.HTTPError) as exc:
        parser.error(str(exc))
    print(f"{args.output} ({len(result.workers)} workers; isolated prefill HTTP cost, not GPU time)")
    return 0
