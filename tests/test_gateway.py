import asyncio
from contextlib import suppress
import json
import os
from time import monotonic
import unittest
from unittest.mock import patch

try:
    import httpx
    from pdserve.gateway.app import create_app
    from pdserve.gateway.config import GatewayConfig
    from pdserve.gateway.pool import Overloaded, Pool, prefix_keys
except ImportError as exc:
    raise unittest.SkipTest("install .[serve] for gateway tests") from exc


def config(**changes):
    return GatewayConfig.model_validate({
        "model": "fixture", "poll_interval_s": 60.0, "health_ttl_s": 120.0,
        "prefills": [{"id": "p0", "url": "http://p0", "bootstrap": "http://b0"},
                     {"id": "p1", "url": "http://p1", "bootstrap": "http://b1"}],
        "decodes": [{"id": "d0", "url": "http://d0"}], **changes,
    })


def healthy(pool):
    for worker in pool.prefills + pool.decodes:
        worker.healthy = True
        worker.healthy_at = monotonic()
        worker.engine_id = "engine-" + worker.config.id


class PoolTests(unittest.TestCase):
    def test_prefill_work_and_handoff_ownership_release_independently(self):
        pool = Pool(config())
        healthy(pool)
        lease = pool.reserve("a", [1] * 65)
        lease.finish_prefill()
        lease.finish_prefill()
        self.assertEqual(lease.prefill.reserved_us, 0)
        self.assertEqual(lease.prefill.inflight, 1)
        lease.release()
        lease.finish_prefill()
        lease.release()
        self.assertTrue(all(w.inflight == 0 and w.reserved_us == 0 for w in pool.prefills + pool.decodes))

    def test_reservations_affect_next_request_and_release_once(self):
        pool = Pool(config())
        healthy(pool)
        a = pool.reserve("a", [1] * 65)
        b = pool.reserve("b", [2] * 65)
        self.assertEqual([a.prefill.config.id, b.prefill.config.id], ["p0", "p1"])
        a.release()
        a.release()
        b.release()
        self.assertEqual([w.inflight for w in pool.prefills + pool.decodes], [0, 0, 0])

    def test_warm_prefix_and_stale_inventory(self):
        pool = Pool(config())
        healthy(pool)
        keys = prefix_keys([1] * 64, 16, "0")
        self.assertEqual(len(keys), 3)
        pool.prefills[1].blocks = set(keys)
        pool.prefills[1].cache_ready = True
        warm = pool.reserve("warm", [1] * 64)
        self.assertEqual(warm.prefill.config.id, "p1")
        self.assertEqual(warm.decision["candidates"][0]["reused_tokens"]["gpu"], 48)
        warm.release()
        pool.prefills[1].cache_ready = False
        cold = pool.reserve("cold", [1] * 64)
        self.assertEqual(cold.prefill.config.id, "p0")
        cold.release()
        pool.prefills[0].healthy_at -= 121
        fresh = pool.reserve("fresh", [1] * 64)
        self.assertEqual(fresh.prefill.config.id, "p1")
        fresh.release()

    def test_worker_capacity_and_gateway_admission(self):
        pool = Pool(config(max_inflight=1))
        healthy(pool)
        pool.enter()
        with self.assertRaises(Overloaded):
            pool.enter()
        pool.decodes[0].observed_requests = 16
        with self.assertRaises(Overloaded):
            pool.reserve("over", [1])
        self.assertTrue(all(w.inflight == 0 for w in pool.prefills))

    def test_invalid_topology_is_rejected(self):
        with self.assertRaises(ValueError):
            config(unknown_field=True)
        with self.assertRaises(ValueError):
            config(prefills=[{"id": "p0", "url": "http://p0"}])
        with self.assertRaises(ValueError):
            config(request_timeout_s=float("nan"))


class BodyStream(httpx.AsyncByteStream):
    def __init__(self, chunks, wait=None):
        self.chunks = chunks
        self.wait = wait
        self.closed = False

    async def __aiter__(self):
        for chunk in self.chunks:
            yield chunk
        if self.wait:
            await self.wait.wait()

    async def aclose(self):
        self.closed = True


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.streams = []
        self.mode = "success"
        self.block = asyncio.Event()
        self.started = asyncio.Event()
        self.p_cancelled = False
        self.version = "0.27.1+cu129"
        self.engine = "engine0"
        self.cfg = config(request_timeout_s=0.7, api_key_env="TEST_PD_KEY", admin_api_key_env="TEST_ADMIN_KEY")
        with patch.dict(os.environ, {"TEST_PD_KEY": "client", "TEST_ADMIN_KEY": "admin"}):
            self.app = create_app(self.cfg, transport=httpx.MockTransport(self.backend))
        self.lifespan = self.app.router.lifespan_context(self.app)
        await self.lifespan.__aenter__()
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app), base_url="http://gateway",
                                       headers={"Authorization": "Bearer client"})
        for _ in range(100):
            if self.app.state.pool.ready():
                break
            await asyncio.sleep(0.001)
        self.assertTrue(self.app.state.pool.ready())

    async def asyncTearDown(self):
        await self.client.aclose()
        await self.lifespan.__aexit__(None, None, None)

    async def backend(self, request):
        path = request.url.path
        if path == "/health":
            return httpx.Response(200)
        if path == "/version":
            return httpx.Response(200, json={"version": self.version})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "fixture"}]})
        if path == "/metrics":
            return httpx.Response(200, text='vllm:num_requests_running{model_name="fixture"} 0\n'
                                           'vllm:num_requests_waiting{model_name="fixture"} 0\n')
        if path == "/query":
            return httpx.Response(200, json={"0": {"engine_id": self.engine}})
        if path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1] * 65})
        self.assertEqual(path, "/v1/completions")
        body = json.loads(request.content)
        self.calls.append((str(request.url.host), body, request.headers["x-request-id"]))
        if request.url.host.startswith("p"):
            if self.mode == "prefill_error":
                await asyncio.sleep(0.01)
                return httpx.Response(500)
            if self.mode == "prefill_wait":
                try:
                    await self.block.wait()
                except asyncio.CancelledError:
                    self.p_cancelled = True
                    raise
            return httpx.Response(200, json={"choices": [{"text": "first"}]})
        self.started.set()
        if self.mode == "decode_error":
            return httpx.Response(500)
        wait = self.block if self.mode in ("wait", "prefill_error", "prefill_wait") else None
        if self.mode in ("wait", "prefill_error"):
            chunks = []
        elif body["stream"]:
            chunks = [b'data: {"choices":[{"text":"x"}]}\n', b'\ndata: [DO', b'NE]\n\n']
            if self.mode == "truncated":
                chunks = chunks[:1]
            elif self.mode == "metadata_only":
                chunks = [b': keepalive\r\n\r\ndata: {"choices":[{"text":""}]}\r\n\r\n',
                          b'data: {"choices":[],"usage":{"completion_tokens":0}}\r\n\r\n',
                          b'data: [DONE]\r\n\r\n']
            elif self.mode == "crlf":
                chunks = [b': keepalive\r', b'\n\r\ndata: {"choices":[{"text":""}]}\r\n\r\n',
                          b'data: {"choices":[{"text":"private answer"}]}\r\n\r\n',
                          b'data: [DONE]\r\n\r\n']
            elif self.mode == "fail_after_content":
                chunks = [b'data: {"choices":[{"text":"partial"}]}\n\n']
        else:
            chunks = [b'{"choices":[{"text":"x"}],"usage":{"completion_tokens":1}}']
        stream = BodyStream(chunks, wait)
        self.streams.append(stream)
        return httpx.Response(200, stream=stream)

    async def send(self, **changes):
        return await self.client.post("/v1/completions", json={"model": "fixture", "prompt": "hello", **changes})

    def assert_released(self):
        self.assertEqual(self.app.state.pool.active, 0)
        self.assertTrue(all(w.inflight == 0 for w in self.app.state.pool.prefills + self.app.state.pool.decodes))
        self.assertTrue(all(w.reserved_us == 0 for w in self.app.state.pool.prefills))
        self.assertTrue(all(s.closed for s in self.streams))

    async def test_nonstream_handoff_and_metrics(self):
        response = await self.send()
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["choices"][0]["text"], "x")
        p, d = sorted(self.calls, reverse=True)
        self.assertEqual(p[2], d[2])
        self.assertEqual(p[1]["max_tokens"], 1)
        self.assertFalse(p[1]["stream"])
        self.assertEqual(p[1]["prompt"], [1] * 65)
        self.assertEqual(d[1]["kv_transfer_params"]["remote_bootstrap_addr"], "http://b0")
        self.assertEqual(d[1]["kv_transfer_params"]["remote_engine_id"], "engine0")
        self.assertEqual(p[1]["kv_transfer_params"]["transfer_id"], d[1]["kv_transfer_params"]["transfer_id"])
        self.assert_released()
        metrics = await self.client.get("/metrics")
        self.assertIn('pdserve_requests_total{outcome="success"} 1.0', metrics.text)

    async def test_request_observations_cover_stream_content_and_no_content(self):
        self.mode = "crlf"
        with self.assertLogs("pdserve.requests", level="INFO") as captured:
            response = await self.send(stream=True)
        records = [json.loads(r.getMessage()) for r in captured.records]
        terminal = [r for r in records if r.get("event") == "request_end"]
        self.assertEqual(len(terminal), 1)
        record = terminal[0]
        self.assertEqual(record["request_id"], response.headers["x-request-id"])
        self.assertEqual(record["outcome"], "success")
        self.assertLessEqual(record["first_content_s"], record["elapsed_s"])
        self.assertEqual(record["prompt_tokens"], 65)
        self.assertIsNone(record["completion_tokens"])
        self.assertIn("prefill_http", record["durations_s"])
        self.assertIn("tokenization", record["durations_s"])
        self.assertIn("response_complete", record["offsets_us"])
        self.assertNotIn("private answer", json.dumps(records))
        self.assertNotIn("hello", json.dumps(records))
        self.mode = "metadata_only"
        with self.assertLogs("pdserve.requests", level="INFO") as captured:
            response = await self.send(stream=True)
        terminal = [json.loads(r.getMessage()) for r in captured.records if '"request_end"' in r.getMessage()]
        self.assertEqual(terminal[0]["outcome"], "success")
        self.assertIsNone(terminal[0]["first_content_s"])
        self.assertEqual(terminal[0]["completion_tokens"], 0)
        metrics = (await self.client.get("/metrics")).text
        self.assertIn('pdserve_stream_first_content_seconds_count{outcome="success"} 1.0', metrics)
        self.assertIn('pdserve_stage_seconds_count{outcome="success",stage="prefill_http"} 2.0', metrics)
        self.assert_released()

    async def test_buffered_completion_does_not_invent_first_token_latency(self):
        with self.assertLogs("pdserve.requests", level="INFO") as captured:
            await self.send(prompt=[1] * 65)
        terminal = [json.loads(r.getMessage()) for r in captured.records if '"request_end"' in r.getMessage()][0]
        self.assertIsNone(terminal["first_content_s"])
        self.assertEqual(terminal["completion_tokens"], 1)
        self.assertNotIn("tokenization", terminal["durations_s"])
        self.assert_released()

    async def test_rejections_have_exactly_one_terminal_observation(self):
        with self.assertLogs("pdserve.requests", level="INFO") as captured:
            await self.client.post("/v1/completions", headers={"Authorization": "bad"}, json={})
            self.app.state.pool.active = self.cfg.max_inflight
            try:
                await self.send()
            finally:
                self.app.state.pool.active = 0
            await self.send(prompt=[])
        terminal = [json.loads(r.getMessage()) for r in captured.records if '"request_end"' in r.getMessage()]
        self.assertEqual([r["outcome"] for r in terminal], ["401", "429", "400"])
        self.assertTrue(all(r["first_content_s"] is None and r["prefill"] is None for r in terminal))
        self.assert_released()

    async def test_failed_stream_keeps_content_observation_out_of_success_bucket(self):
        self.mode = "fail_after_content"
        with self.assertLogs("pdserve.requests", level="INFO") as captured:
            response = await self.send(stream=True)
        terminal = [json.loads(r.getMessage()) for r in captured.records if '"request_end"' in r.getMessage()]
        self.assertEqual(len(terminal), 1)
        self.assertEqual(terminal[0]["outcome"], "stream_error")
        self.assertIsNotNone(terminal[0]["first_content_s"])
        self.assertNotIn("[DONE]", response.text)
        metrics = (await self.client.get("/metrics")).text
        self.assertIn('pdserve_stream_first_content_seconds_count{outcome="stream_error"} 1.0', metrics)
        self.assertNotIn('pdserve_stream_first_content_seconds_count{outcome="success"}', metrics)
        self.assert_released()

    async def test_split_sse_done_and_truncated_stream(self):
        response = await self.send(stream=True)
        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.content.endswith(b"data: [DONE]\n\n"))
        self.assert_released()
        self.mode = "truncated"
        response = await self.send(stream=True)
        self.assertIn('"error"', response.text)
        self.assertNotIn("[DONE]", response.text)
        self.assert_released()

    async def test_prefill_failure_cancels_waiting_decode(self):
        self.mode = "prefill_error"
        response = await self.send()
        self.assertEqual(response.status_code, 502)
        self.assert_released()

    async def test_decode_failure_releases_pair(self):
        self.mode = "decode_error"
        response = await self.send()
        self.assertEqual(response.status_code, 502)
        self.assert_released()

    async def test_total_timeout_releases_pair(self):
        self.mode = "wait"
        with self.assertLogs("pdserve.requests", level="INFO") as captured:
            response = await self.send()
        self.assertEqual(response.status_code, 504)
        terminal = [json.loads(r.getMessage()) for r in captured.records if '"request_end"' in r.getMessage()]
        self.assertEqual([r["outcome"] for r in terminal], ["504"])
        self.assertIsNone(terminal[0]["first_content_s"])
        self.assert_released()

    async def test_client_cancellation_and_global_admission(self):
        self.mode = "wait"
        self.cfg.max_inflight = 1
        task = asyncio.create_task(self.send())
        await asyncio.wait_for(self.started.wait(), 1)
        response = await self.send()
        self.assertEqual(response.status_code, 429)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        self.assert_released()

    async def test_completed_prefill_does_not_charge_a_long_decode_to_the_queue(self):
        self.mode = "wait"
        task = asyncio.create_task(self.send(prompt=[1] * 65))
        try:
            await asyncio.wait_for(self.started.wait(), 1)
            pool = self.app.state.pool
            warm = pool.prefills[0]
            # The HTTP prefill has completed, but the decoder is still blocked.
            self.assertEqual(warm.reserved_us, 0)
            # Retain handoff ownership until decode finishes; this is not an
            # acknowledgement that the connector has freed remote KV memory.
            self.assertEqual(warm.inflight, 1)
            self.assertEqual(pool.decodes[0].inflight, 1)
            warm.blocks = set(prefix_keys([1] * 65, 16, "0"))
            warm.cache_ready = True
            probe = pool.reserve("next", [1] * 65)
            try:
                self.assertEqual(probe.prefill.config.id, "p0")
                self.assertEqual(probe.decision["candidates"][0]["queue_us"], 0)
            finally:
                probe.release()
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self.assert_released()

    async def test_done_is_withheld_until_prefill_finishes(self):
        self.mode = "prefill_wait"
        response = await self.send(stream=True)
        self.assertNotIn("[DONE]", response.text)
        self.assertIn("backend stream failed", response.text)
        self.assertTrue(self.p_cancelled)
        self.assert_released()

    async def test_slow_client_send_cannot_hold_capacity_past_deadline(self):
        payload = json.dumps({"model": "fixture", "prompt": [1] * 65, "stream": True}).encode()
        sent = False
        never = asyncio.Event()

        async def receive():
            nonlocal sent
            if not sent:
                sent = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await never.wait()

        async def send(message):
            if message["type"] == "http.response.body":
                await never.wait()

        scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.4"},
                 "method": "POST", "scheme": "http", "path": "/v1/completions", "query_string": b"",
                 "root_path": "", "http_version": "1.1", "server": ("gateway", 80), "client": ("client", 123),
                 "headers": [(b"authorization", b"Bearer client"), (b"content-type", b"application/json")]}
        with self.assertRaises((TimeoutError, asyncio.TimeoutError)):
            await self.app(scope, receive, send)
        self.assert_released()

    async def test_validation_auth_and_drain(self):
        self.assertEqual((await self.send(kv_transfer_params={})).status_code, 400)
        self.assertEqual((await self.send(prompt=[])).status_code, 400)
        self.assertEqual((await self.send(model="wrong")).status_code, 400)
        self.assertEqual((await self.send(top_k=0)).status_code, 400)
        self.assertEqual((await self.client.post("/v1/completions", headers={"Authorization": "bad"}, json={})).status_code, 401)
        self.assertEqual((await self.client.post("/admin/workers/p0/drain")).status_code, 401)
        auth = {"Authorization": "Bearer admin"}
        self.assertEqual((await self.client.post("/admin/workers/p0/drain", headers=auth)).status_code, 200)
        response = await self.send()
        self.assertEqual(response.headers["x-pd-prefill"], "p1")
        await self.client.post("/admin/workers/p1/drain", headers=auth)
        self.assertEqual((await self.client.get("/readyz")).status_code, 503)
        self.assertEqual((await self.send()).status_code, 503)
        await self.client.post("/admin/workers/p0/resume", headers=auth)
        self.assertEqual((await self.send()).status_code, 200)
        self.assert_released()

    async def test_restart_and_version_mismatch_fence_cache(self):
        worker = self.app.state.pool.prefills[0]
        worker.blocks = {"stale"}
        worker.cache_ready = True
        previous_epoch = worker.epoch
        self.engine = "new-engine"
        await self.app.state.backend.poll(worker, True)
        self.assertEqual(worker.epoch, previous_epoch + 1)
        self.assertFalse(worker.cache_ready)
        self.assertFalse(worker.blocks)
        self.version = "different"
        await self.app.state.backend.poll(worker, True)
        self.assertFalse(worker.healthy)


if __name__ == "__main__":
    unittest.main()
