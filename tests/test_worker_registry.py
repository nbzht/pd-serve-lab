import asyncio
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import test_gateway as gateway
from pdserve.gateway.config import GatewayConfig


class RegistryHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.files = TemporaryDirectory()
        self.addCleanup(self.files.cleanup)
        folder = Path(self.files.name)
        self.file = folder / "workers.json"
        self.path = folder / "gateway.json"
        self.first = dict(id="p", url="http://pa", bootstrap="http://ba")
        self.second = dict(id="p", url="http://pb", bootstrap="http://bb")
        self.decoder = dict(id="d", url="http://decode")
        self.desired([self.first])
        self.path.write_text(json.dumps(dict(model="fixture", topology_file="workers.json",
                                             admin_api_key_env="PD_TEST_ADMIN",
                                             poll_interval_s=60.0, health_ttl_s=120.0)))
        self.block = asyncio.Event()
        self.entered = asyncio.Event()
        self.hold = None
        self.dispatched = []
        self.admin = {"Authorization": "Bearer test-admin"}
        with patch.dict(os.environ, PD_TEST_ADMIN="test-admin"):
            self.app = gateway.create_app(GatewayConfig.load(self.path),
                                          transport=gateway.httpx.MockTransport(self.backend))
        self.life = self.app.router.lifespan_context(self.app)
        await self.life.__aenter__()
        self.addAsyncCleanup(self.life.__aexit__, None, None, None)
        self.client = gateway.httpx.AsyncClient(transport=gateway.httpx.ASGITransport(app=self.app),
                                               base_url="http://gateway")
        self.addAsyncCleanup(self.client.aclose)
        for _ in range(100):
            if self.app.state.pool.ready():
                break
            await asyncio.sleep(0.001)
        self.assertTrue(self.app.state.pool.ready())

    def desired(self, prefills, decodes=None):
        self.file.write_text(json.dumps({"prefills": prefills,
                                        "decodes": [self.decoder] if decodes is None else decodes}))

    async def backend(self, request):
        host, path = request.url.host, request.url.path
        if (host, path) == self.hold:
            self.entered.set()
            await self.block.wait()
        if path == "/v1/completions":
            payload = json.loads(request.content)
            self.dispatched.append((host, payload["kv_transfer_params"]))
        if path == "/metrics":
            return gateway.httpx.Response(200, text='vllm:num_requests_running{} 0\nvllm:num_requests_waiting{} 0\n')
        data = {"/health": {}, "/version": {"version": "0.27.1" if host != "bad" else "0.0.1"},
                "/v1/models": {"data": [{"id": "fixture"}]}, "/query": {"0": {"engine_id": host}},
                "/v1/completions": {"choices": [{"text": "ok"}]}, "/tokenize": {"tokens": [1, 2]}}
        return gateway.httpx.Response(200, json=data[path])

    async def apply(self):
        return await self.client.post("/admin/topology/reconcile", headers=self.admin)

    async def status(self):
        return (await self.client.get("/admin/workers", headers=self.admin)).json()

    async def send(self, prompt):
        return await self.client.post("/v1/completions", json={"model": "fixture", "prompt": prompt})

    async def test_cutover_owns_old_lease_and_bootstrap_until_completion(self):
        self.hold = ("pa", "/v1/completions")
        original = asyncio.create_task(self.send([1, 2]))
        try:
            await asyncio.wait_for(self.entered.wait(), 2)
            before = await self.status()
            old = before["workers"][0]["generation"]
            self.desired([self.second])
            result = await self.apply()
            self.assertEqual(result.status_code, 200, result.text)
            new = result.json()["activated"][0]["generation"]
            self.assertNotEqual(old, new)
            self.assertEqual((await self.status())["retired"], [
                {"id": "p", "generation": old, "inflight": 1, "tokenizing": 0}])
            after = await self.send([3, 4])
            self.assertEqual(after.headers["x-pd-prefill-generation"], new)
            decode_calls = [params for host, params in self.dispatched if host == "decode"]
            self.assertEqual([(x["remote_engine_id"], x["remote_bootstrap_addr"]) for x in decode_calls],
                             [("ba", "http://ba"), ("bb", "http://bb")])
            self.desired([self.first])
            self.assertEqual((await self.apply()).status_code, 409)
            stale = await self.client.post("/admin/workers/p/drain", headers=self.admin, params={"generation": old})
            self.assertEqual(stale.status_code, 409)
        finally:
            self.block.set()
            response = await original
        self.assertEqual(response.headers["x-pd-prefill-generation"], old)
        self.assertEqual((await self.status())["retired"], [])
        self.assertEqual((await self.apply()).status_code, 200)
        self.assertEqual((await self.apply()).json()["activated"], [])

    async def test_decoder_replacement_preserves_queued_request_and_old_response(self):
        pool = self.app.state.pool
        pool.config.max_inflight = 1
        pool.config.max_pending = 1
        pool.config.max_queue_wait_ms = 2000
        self.hold = ("decode", "/v1/completions")
        first = asyncio.create_task(self.send([1]))
        queued = None
        try:
            await asyncio.wait_for(self.entered.wait(), 2)
            queued = asyncio.create_task(self.send([2]))
            for _ in range(100):
                if self.app.state.scheduler.pending:
                    break
                await asyncio.sleep(0.001)
            self.assertTrue(self.app.state.scheduler.pending)
            self.desired([self.first], [dict(id="d", url="http://decode-new")])
            result = await self.apply()
            result.raise_for_status()
            self.assertEqual((await self.status())["retired"][0]["id"], "d")
            self.assertFalse(queued.done())
        finally:
            self.block.set()
            old = await first
        new = await queued
        self.assertEqual(old.headers["x-pd-decode-generation"], result.json()["withdrawn"][0]["generation"])
        self.assertEqual(new.headers["x-pd-decode-generation"], result.json()["activated"][0]["generation"])
        self.assertEqual((await self.status())["retired"], [])

    async def test_inflight_tokenization_survives_removal(self):
        self.hold = ("pa", "/tokenize")
        task = asyncio.create_task(self.send("hello"))
        try:
            await asyncio.wait_for(self.entered.wait(), 2)
            self.desired([self.second])
            (await self.apply()).raise_for_status()
            old = (await self.status())["retired"][0]
            self.assertEqual((old["tokenizing"], old["inflight"]), (1, 0))
        finally:
            self.block.set()
            response = await task
        response.raise_for_status()
        self.assertEqual([host for host, _ in self.dispatched if host != "decode"], ["pb"])
        self.assertEqual((await self.status())["retired"], [])

    async def test_failed_candidate_edit_race_and_concurrent_reconcile(self):
        before = await self.status()
        self.desired([self.second], [dict(id="d", url="http://bad")])
        self.assertEqual((await self.apply()).status_code, 503)
        self.assertEqual(await self.status(), before)
        self.desired([self.second])
        self.hold = ("pb", "/health")
        applying = asyncio.create_task(self.apply())
        try:
            await asyncio.wait_for(self.entered.wait(), 2)
            self.assertEqual((await self.apply()).status_code, 409)
            (await self.send([1])).raise_for_status()
            self.desired([self.first])
        finally:
            self.block.set()
            response = await applying
        self.assertEqual(response.status_code, 409)
        self.assertEqual((await self.status())["revision"], before["revision"])

    async def test_role_removal_restart_input_and_auth(self):
        self.desired([], [])
        self.assertEqual((await self.client.post("/admin/topology/reconcile")).status_code, 401)
        self.assertTrue(self.app.state.pool.ready())
        (await self.apply()).raise_for_status()
        self.assertEqual((await self.send([1])).status_code, 503)
        self.assertEqual(GatewayConfig.load(self.path).prefills, [])
        self.desired([self.second])
        (await self.apply()).raise_for_status()
        self.assertEqual((await self.send([1])).status_code, 200)
        # Invalid edited files cannot partially change active membership.
        revision = (await self.status())["revision"]
        self.desired([self.first, dict(self.second, id="another", bootstrap=self.first["bootstrap"])])
        self.assertEqual((await self.apply()).status_code, 422)
        with self.assertRaises(ValueError):
            GatewayConfig.load(self.path)
        self.assertEqual((await self.status())["revision"], revision)
