"""Exercise a private gateway deployment and record functional evidence, without prompts or credentials."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from importlib.metadata import version
from hashlib import sha256
import json
import os
from pathlib import Path

import httpx

from .gateway.config import GatewayConfig
from .gateway.pool import prefix_keys
from .mooncake_routing import LOCAL_HITS, LOCAL_QUERIES, EXTERNAL_HITS, counter_delta, wait_until
from .mooncake_smoke import read_metrics, prefix_hashes


def probe(cfg):
    headers = {"Authorization": "Bearer " + os.environ[cfg.api_key_env]}
    admin = {"Authorization": "Bearer " + os.environ[cfg.admin_api_key_env]}
    base = f"http://127.0.0.1:{cfg.port}"
    with httpx.Client(base_url=base, headers=headers, timeout=60, trust_env=False) as client:
        def complete(prompt, **extra):
            response = client.post("/v1/completions", json={"model": cfg.model, "prompt": prompt,
                                   "max_tokens": 8, "temperature": 0.0, "ignore_eos": True, **extra})
            response.raise_for_status()
            return response

        def workers():
            response = client.get("/admin/workers", headers=admin)
            response.raise_for_status()
            return response.json()["workers"]

        def control(worker, action):
            response = client.post(f"/admin/workers/{worker}/{action}", headers=admin)
            response.raise_for_status()
            return response.json()

        def counters():
            result = {w.id: read_metrics(w.url, 5, (LOCAL_QUERIES, LOCAL_HITS)) for w in cfg.prefills}
            result["decode"] = read_metrics(cfg.decodes[0].url, 5, (EXTERNAL_HITS,))
            return result

        initial = counters()
        prime = [120 + i % 8 for i in range(49)]
        prompt = prime + [128] * 32
        expected = cfg.prefills[-1].id
        if len(cfg.prefills) == 2:
            control(cfg.prefills[0].id, "drain")
        first = complete(prime)
        assert first.headers["x-pd-prefill"] == expected
        if len(cfg.prefills) == 2:
            control(cfg.prefills[0].id, "resume")
        state = wait_until(workers, lambda rows: any(w["id"] == expected and w["cache_ready"]
                          and w["cached_blocks"] >= 3 for w in rows), 30, "KV observation")
        # Compare the independent gateway hash implementation to this installed vLLM build.
        native = prefix_hashes(prompt, 16, release=cfg.vllm_release)
        assert prefix_keys(prompt, 16, cfg.hash_seed) == native
        before = counters()
        routed = complete(prompt)
        assert routed.headers["x-pd-prefill"] == expected
        delta = wait_until(lambda: counter_delta(before, counters()),
                           lambda rows: rows[expected][LOCAL_HITS] == 48 and rows["decode"][EXTERNAL_HITS] > 0,
                           30, "KV-aware handoff")
        if len(cfg.prefills) == 2:
            assert delta[cfg.prefills[0].id][LOCAL_QUERIES] == 0
        streamed = complete([140] * 65, stream=True)
        assert streamed.content.endswith(b"data: [DONE]\n\n") and b'"error"' not in streamed.content
        text = complete("token4")
        assert text.json()["usage"]["prompt_tokens"] > 0

        def concurrent(index):
            response = client.post("/v1/completions", json={"model": cfg.model, "prompt": [150 + index] * 65,
                                   "max_tokens": 32, "ignore_eos": True, "temperature": 0.0})
            assert response.status_code in (200, 429), response.text
            return {"status": response.status_code, "prefill": response.headers.get("x-pd-prefill"),
                    "decode": response.headers.get("x-pd-decode")}

        with ThreadPoolExecutor(max_workers=8) as executor:
            concurrent_results = list(executor.map(concurrent, range(8)))
        assert any(row["status"] == 200 for row in concurrent_results)
        settled = wait_until(workers, lambda rows: all(w["inflight"] == 0 for w in rows), 10, "request cleanup")
        for worker in cfg.prefills:
            control(worker.id, "drain")
        assert client.get("/readyz").status_code == 503
        rejected = client.post("/v1/completions", json={"model": cfg.model, "prompt": [1]})
        assert rejected.status_code == 503
        control(expected, "resume")
        resumed = complete([180] * 33)
        assert resumed.headers["x-pd-prefill"] == expected
        for worker in cfg.prefills:
            control(worker.id, "resume")
        metrics = client.get("/metrics").text
        assert "pdserve_inflight 0.0" in metrics
        root = Path(__file__).resolve().parents[1]
        source_files = list((root / "pdserve/gateway").glob("*.py")) + [
            root / name for name in ("pdserve/__main__.py", "pdserve/placement.py", "pdserve/vllm_kv.py",
                                     "pdserve/gateway_probe.py", "scripts/mooncake_smoke.sh", "scripts/gateway_smoke.sh")]
        return {"schema_version": 1, "source": "pdserve-gateway-mooncake", "topology": f"{len(cfg.prefills)}P1D",
                "source_sha256": {p.relative_to(root).as_posix(): sha256(p.read_bytes()).hexdigest()
                                  for p in sorted(source_files)},
                "vllm_version": version("vllm"), "mooncake_version": version("mooncake-transfer-engine"),
                "gateway_dependencies": {name: version(name) for name in (
                    "fastapi", "httpx", "uvicorn", "pydantic", "prometheus-client", "pyzmq", "msgspec")},
                "selected_prefill": routed.headers["x-pd-prefill"], "selected_decode": routed.headers["x-pd-decode"],
                "request_id": routed.headers["x-request-id"], "native_hash_match": True,
                "routing_counter_delta": delta, "stream_done": True, "text_prompt": True,
                "concurrent_requests": concurrent_results, "drain_resume": True,
                "worker_inflight_after_burst": {w["id"]: w["inflight"] for w in settled},
                "total_counter_delta": counter_delta(initial, counters())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output already exists")
    result = probe(GatewayConfig.load(args.config))
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(result, out, indent=2)
        out.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
