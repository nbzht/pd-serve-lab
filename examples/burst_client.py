"""Send a finite shared-prefix burst and retain every HTTP outcome (no retries)."""

import argparse
import asyncio
from collections import Counter
import json
import os
from time import perf_counter

import httpx


def positive(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return result


async def run(args):
    gate = asyncio.Semaphore(args.concurrency)
    key = os.environ.get("PDSERVE_API_KEY")
    headers = {"Authorization": "Bearer " + key} if key else {}
    prefix = "Prefill computes prompt KV states. Decode generates tokens using that context. " * args.prefix_repeats
    async with httpx.AsyncClient(timeout=args.timeout, headers=headers, trust_env=False,
                                 limits=httpx.Limits(max_connections=args.concurrency)) as client:
        async def send(index):
            async with gate:
                start = perf_counter()
                try:
                    response = await client.post(args.base_url.rstrip("/") + "/completions", json={
                        "model": args.model, "prompt": prefix + f"\nRequest {index}: explain the tradeoffs.",
                        "max_tokens": args.max_tokens, "temperature": 0})
                    result = {"request": index, "status": response.status_code,
                              "request_id": response.headers.get("x-request-id"),
                              "prefill": response.headers.get("x-pd-prefill")}
                except httpx.HTTPError as exc:
                    result = {"request": index, "status": "transport_error", "error_type": type(exc).__name__}
                result["elapsed_ms"] = round((perf_counter() - start) * 1000, 2)
                return result

        results = await asyncio.gather(*(send(i) for i in range(args.requests)))
    print(json.dumps({"scope": "Finite client burst; elapsed time excludes the client concurrency gate",
                      "outcomes": dict(Counter(str(r["status"]) for r in results)), "requests": results}, indent=2))
    return 0 if all(r["status"] == 200 for r in results) else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=positive, default=16)
    parser.add_argument("--concurrency", type=positive, default=8)
    parser.add_argument("--max-tokens", type=positive, default=128)
    parser.add_argument("--prefix-repeats", type=positive, default=24)
    parser.add_argument("--timeout", type=positive, default=120)
    raise SystemExit(asyncio.run(run(parser.parse_args())))
