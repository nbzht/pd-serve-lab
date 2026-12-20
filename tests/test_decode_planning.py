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


class DecodeHTTPTests(unittest.IsolatedAsyncioTestCase):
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
