"""Exercise online replacement on an exclusive dynamic 2P1D local launcher."""

import argparse
import asyncio
import json
import os
from pathlib import Path
from time import monotonic

import httpx


async def run(directory):
    config = json.loads((directory / "gateway.json").read_text())
    if config.get("topology_file") != "workers.json":
        raise ValueError("expected a dedicated launcher with PDSERVE_DYNAMIC_WORKERS=1")
    topology = directory / "workers.json"
    original = topology.read_bytes()
    desired = json.loads(original)
    if len(desired["prefills"]) != 2 or len(desired["decodes"]) != 1:
        raise ValueError("expected exactly two prefills and one decode")
    first, second = desired["prefills"]
    active_id = first["id"]
    admin = {"Authorization": "Bearer " + os.environ[config["admin_api_key_env"]]}
    api = ({"Authorization": "Bearer " + os.environ[config["api_key_env"]]}
           if config.get("api_key_env") else {})
    base = f"http://127.0.0.1:{config['port']}"
    async with httpx.AsyncClient(base_url=base, timeout=120, trust_env=False) as client:
        async def apply(raw):
            staging = topology.with_suffix(".smoke.tmp")
            with staging.open("xb") as stream:
                stream.write(raw)
            staging.replace(topology)
            return await client.post("/admin/topology/reconcile", headers=admin)

        def manifest(prefill):
            return json.dumps(dict(desired, prefills=[prefill])).encode()

        async def inventory():
            response = await client.get("/admin/workers", headers=admin)
            response.raise_for_status()
            return response.json()

        async def completion(length):
            response = await client.post("/v1/completions", headers=api, json={
                "model": config["model"], "prompt": "Explain how a serving gateway drains a worker. ",
                "max_tokens": length, "temperature": 0, "ignore_eos": True})
            response.raise_for_status()
            data = response.json()
            assert data["choices"][0]["text"] and data["usage"]["completion_tokens"] == length
            return {"id": response.headers["x-request-id"], "worker": response.headers["x-pd-prefill"],
                    "generation": response.headers["x-pd-prefill-generation"], "output_tokens": length}

        start = await inventory()
        if start["retired"] or any(not w["ready"] or w["inflight"] or w["tokenizing"] for w in start["workers"]):
            raise ValueError("requires an idle, ready, exclusively owned pool")
        owner = None
        try:
            (await apply(manifest(first))).raise_for_status()
            old = next(w["generation"] for w in start["workers"] if w["id"] == active_id)
            # Use a non-bootstrap endpoint as a deliberately incompatible candidate.
            bad = dict(second, id=active_id, bootstrap=second["url"])
            rejected = await apply(manifest(bad))
            assert rejected.status_code == 503, rejected.text
            assert next(w["generation"] for w in (await inventory())["workers"] if w["id"] == active_id) == old
            owner = asyncio.create_task(completion(256))
            deadline = monotonic() + 10
            while not any(w["id"] == active_id and w["inflight"] for w in (await inventory())["workers"]):
                if owner.done() or monotonic() >= deadline:
                    raise RuntimeError("could not observe old generation holding the request")
                await asyncio.sleep(0.005)
            result = await apply(manifest(dict(second, id=active_id)))
            result.raise_for_status()
            new = result.json()["activated"][0]["generation"]
            retired = (await inventory())["retired"]
            assert old != new and any(w["generation"] == old and w["inflight"] == 1 for w in retired)
            after = await completion(12)
            before = await owner
            assert after["generation"] == new and before["generation"] == old
            assert after["worker"] == before["worker"] == active_id
            assert not (await inventory())["retired"]
            repeat = await client.post("/admin/topology/reconcile", headers=admin)
            repeat.raise_for_status()
            assert repeat.json()["activated"] == []
            summary = {"incompatible_candidate_status": rejected.status_code, "retired_during_request": retired,
                       "previous_request": before, "subsequent_request": after}
        finally:
            if owner:
                await asyncio.gather(owner, return_exceptions=True)
            (await apply(original)).raise_for_status()
        status = await inventory()
        assert status["revision"] == start["revision"] and not status["retired"]
        summary["restored_revision"] = status["revision"]
        return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="exclusive launcher run directory")
    print(json.dumps(asyncio.run(run(parser.parse_args().run_dir)), indent=2))
