import asyncio
import unittest
from time import monotonic

import test_gateway as gateway
from pdserve.gateway.pool import Pool, Overloaded
from pdserve.gateway.scheduler import Scheduler
from pdserve.gateway.observations import RequestTrace


class DecodePlanningTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.config = gateway.config(
            max_pending=2, max_queue_wait_ms=500, max_decode_waiting=2,
            decodes=[dict(id="d0", url="http://d0"), dict(id="d1", url="http://d1")])
        self.pool = Pool(self.config)
        gateway.healthy(self.pool)

    def test_selects_uncongested_decoder_before_reserving_prefill(self):
        first, second = self.pool.decodes
        first.observed_waiting = 2
        first.observed_requests = 2
        second.observed_running = 3
        second.observed_requests = 3
        lease = self.pool.reserve("a", [1, 2])
        self.assertIs(lease.decode, second)
        self.assertEqual(lease.decision["decode_plan"]["running"], 3)
        lease.release()
        second.observed_waiting = 2
        with self.assertRaises(Overloaded):
            self.pool.reserve("b", [1, 2])
        self.assertFalse(self.pool.leases)

    async def test_queue_rechecks_decode_congestion_before_dispatch(self):
        for worker in self.pool.decodes:
            worker.observed_waiting = 2
        scheduler = Scheduler(self.pool)
        task = asyncio.create_task(scheduler.acquire("a", [1, 2], monotonic() + 2,
                                                    RequestTrace("a", "fixture", "kv-aware")))
        try:
            await asyncio.sleep(0)
            self.assertEqual(len(scheduler.pending), 1)
            self.assertFalse(self.pool.leases)
            self.pool.decodes[1].observed_waiting = 0
            self.pool.notify()
            lease = await asyncio.wait_for(task, 1)
            self.assertEqual(lease.decode.config.id, "d1")
            lease.release()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    def test_requires_queue_configuration(self):
        with self.assertRaises(ValueError):
            gateway.config(max_decode_waiting=1)

    def test_local_execution_requires_capability_and_savings(self):
        cfg = gateway.config(direct_decode_min_savings_ms=1,
                             decodes=[dict(id="d0", url="http://d0", supports_local_prefill=True)])
        pool = Pool(cfg)
        gateway.healthy(pool)
        for worker in pool.prefills:
            worker.observed_requests = 10
        lease = pool.reserve("local", [1] * 65)
        self.assertIsNone(lease.prefill)
        self.assertEqual(lease.decision["execution"]["mode"], "local")
        self.assertEqual(lease.decode.local_reserved_us, 650)
        self.assertTrue(all(w.inflight == 0 for w in pool.prefills))
        lease.release()
        lease.release()
        self.assertEqual(lease.decode.local_reserved_us, 0)
        self.assertEqual(lease.decode.inflight, 0)
        for worker in pool.prefills:
            worker.observed_requests = 0
        normal = pool.reserve("normal", [1] * 65)
        self.assertIsNotNone(normal.prefill)
        normal.release()
        for worker in self.pool.prefills:
            worker.observed_requests = 10
        disabled = self.pool.reserve("disabled", [1] * 65)
        self.assertIsNotNone(disabled.prefill)
        disabled.release()
        with self.assertRaises(ValueError):
            gateway.config(direct_decode_min_savings_ms=0, vllm_release="0.34.0")
        no_capability = Pool(gateway.config(direct_decode_min_savings_ms=0))
        gateway.healthy(no_capability)
        for worker in no_capability.prefills:
            worker.observed_requests = 10
        lease = no_capability.reserve("unsupported", [1] * 65)
        self.assertIsNotNone(lease.prefill)
        lease.release()

    def test_local_reservations_influence_following_decisions(self):
        cfg = gateway.config(direct_decode_min_savings_ms=0,
                             decodes=[dict(id="d0", url="http://d0", supports_local_prefill=True)])
        pool = Pool(cfg)
        gateway.healthy(pool)
        for worker in pool.prefills:
            worker.observed_requests = 1
        first = pool.reserve("first", [1] * 100)
        second = pool.reserve("second", [1] * 100)
        self.assertIsNone(first.prefill)
        self.assertIsNotNone(second.prefill)
        first.release()
        second.release()

    def test_local_path_when_all_prefill_slots_are_owned(self):
        cfg = gateway.config(direct_decode_min_savings_ms=0,
                             decodes=[dict(id="d0", url="http://d0", supports_local_prefill=True)])
        pool = Pool(cfg)
        gateway.healthy(pool)
        for worker in pool.prefills:
            worker.inflight = worker.config.max_inflight
        lease = pool.reserve("local", [1, 2])
        self.assertIsNone(lease.prefill)
        self.assertIsNone(lease.decision["execution"]["pd_estimate_us"])
        lease.release()
        self.assertEqual(pool.decodes[0].local_reserved_us, 0)
        self.assertTrue(all(w.inflight == w.config.max_inflight for w in pool.prefills))
        pool.decodes[0].observed_waiting = 1
        with self.assertRaises(Overloaded):
            pool.reserve("waiting", [1, 2])


class DecodeHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def test_local_execution_uses_only_decoder_for_both_response_modes(self):
        import json

        cfg = gateway.config(direct_decode_min_savings_ms=0,
                             decodes=[dict(id="d0", url="http://d0", supports_local_prefill=True)])
        self.calls = []
        self.streams = []
        self.mode = "success"
        self.version = "0.27.1"
        self.engine = "engine"
        self.started = asyncio.Event()

        async def backend(request):
            return await gateway.GatewayTests.backend(self, request)

        app = gateway.create_app(cfg, transport=gateway.httpx.MockTransport(backend))
        async with app.router.lifespan_context(app):
            for _ in range(100):
                if app.state.pool.ready():
                    break
                await asyncio.sleep(0.001)
            for worker in app.state.pool.prefills:
                worker.observed_requests = 10
            async with gateway.httpx.AsyncClient(transport=gateway.httpx.ASGITransport(app=app),
                                                  base_url="http://gateway") as client:
                for streaming in (False, True):
                    self.calls.clear()
                    response = await client.post("/v1/completions", json={
                        "model": "fixture", "prompt": [1] * 65, "stream": streaming})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.headers["x-pd-execution"], "local")
                    self.assertNotIn("x-pd-prefill", response.headers)
                    self.assertEqual(len(self.calls), 1)
                    self.assertEqual(self.calls[0][0], "d0")
                    self.assertNotIn("kv_transfer_params", self.calls[0][1])
                    self.assertEqual(app.state.pool.decodes[0].local_reserved_us, 0)
                    if streaming:
                        self.assertIn("[DONE]", response.text)
                    else:
                        self.assertEqual(response.json()["choices"][0]["text"], "x")
                self.mode = "decode_error"
                self.calls.clear()
                failed = await client.post("/v1/completions", json={
                    "model": "fixture", "prompt": [1] * 65})
                self.assertEqual(failed.status_code, 502)
                self.assertEqual(len(self.calls), 1)
                self.assertFalse(app.state.pool.leases)
                self.assertEqual(app.state.pool.decodes[0].local_reserved_us, 0)

    async def test_stream_and_buffered_share_congestion_policy(self):
        cfg = gateway.config(max_pending=2, max_queue_wait_ms=500, max_decode_waiting=1)
        waiting = 1

        async def backend(request):
            if request.url.path == "/metrics" and request.url.host == "d0":
                return gateway.httpx.Response(200, text=(
                    "vllm:num_requests_running{} 0\nvllm:num_requests_waiting{} " + str(waiting) + "\n"))
            return await gateway.GatewayTests.backend(self, request)

        self.calls = []
        self.streams = []
        self.mode = "success"
        self.version = "0.27.1"
        self.engine = "engine"
        self.started = asyncio.Event()
        app = gateway.create_app(cfg, transport=gateway.httpx.MockTransport(backend))
        async with app.router.lifespan_context(app):
            for _ in range(100):
                if app.state.pool.ready():
                    break
                await asyncio.sleep(0.001)
            async with gateway.httpx.AsyncClient(transport=gateway.httpx.ASGITransport(app=app),
                                                  base_url="http://gateway") as client:
                for streaming in (False, True):
                    waiting = 1
                    await app.state.backend.poll(app.state.pool.decodes[0], False)
                    task = asyncio.create_task(client.post("/v1/completions", json={
                        "model": "fixture", "prompt": [1, 2], "stream": streaming}))
                    for _ in range(100):
                        if app.state.scheduler.pending:
                            break
                        await asyncio.sleep(0.001)
                    self.assertEqual(len(app.state.scheduler.pending), 1)
                    waiting = 0
                    await app.state.backend.poll(app.state.pool.decodes[0], False)
                    app.state.pool.notify()
                    response = await asyncio.wait_for(task, 2)
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.headers["x-pd-decode"], "d0")
                    if streaming:
                        self.assertIn("[DONE]", response.text)
                    else:
                        self.assertEqual(response.json()["choices"][0]["text"], "x")
                self.assertFalse(app.state.pool.leases)
