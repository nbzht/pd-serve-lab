import asyncio
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, time
import unittest

try:
    import httpx
    from pdserve.gateway.app import create_app
    from pdserve.gateway.config import GatewayConfig
    from pdserve.gateway.cost import CostProfile, PrefillCostModel
    from pdserve.gateway.pool import Pool, prefix_keys
    from pdserve.gateway.profile import collect_profile
except ImportError as exc:
    raise unittest.SkipTest("install .[serve] for cost-profile tests") from exc


def config(**overrides):
    return GatewayConfig.model_validate({
        "model": "fixture", "poll_interval_s": 60.0, "health_ttl_s": 120.0,
        "prefills": [{"id": p, "url": "http://" + p, "bootstrap": "http://b" + p}
                     for p in ("p0", "p1")], "decodes": [{"id": "d0", "url": "http://d0"}], **overrides,
    })


def profile():
    # Deliberately synthetic: p1 processes misses faster, but its cached-context
    # attention cost grows faster. The two axes must not be collapsed to miss count.
    return CostProfile.model_validate({"model": "fixture", "vllm_release": "0.27.1",
        "block_tokens": 16, "created_unix_s": time(), "workers": [
            {"worker_id": p, "engine_id": "engine-" + p, "points": [
                {"uncached_tokens": x, "cached_tokens": y,
                 "samples_us": [base + x * rate + y * context + delta for delta in (-1, 0, 1)]}
                for x in (1, 65, 129) for y in (0, 64, 128)]}
            for p, base, rate, context in (("p0", 100, 10, 1), ("p1", 100, 4, 4))]})


def pool_with_profile():
    pool = Pool(config())
    pool.cost_model = PrefillCostModel(profile(), pool.config)
    for worker in pool.prefills + pool.decodes:
        worker.healthy = True
        worker.healthy_at = monotonic()
        worker.engine_id = "engine-" + worker.config.id
    return pool


class CostTests(unittest.TestCase):
    def test_interpolation_preserves_cached_context_cost_and_bounds(self):
        pool = pool_with_profile()
        model, worker = pool.cost_model, pool.prefills[1]
        result, reason = model.estimate(worker, 65, 32)
        self.assertIsNone(reason)
        self.assertEqual(result, {"prefill_us": 360, "sample_min_us": 359, "sample_max_us": 361})
        self.assertEqual(model.estimate(worker, 260, 128)[1], "outside_profile_grid")
        self.assertEqual(model.estimate(worker, 65, 0, now=model.profile.created_unix_s - 1)[1],
                         "profile_from_future")
        self.assertEqual(model.estimate(worker, 65, 0, now=model.profile.created_unix_s + 86401)[1],
                         "profile_expired")

    def test_profile_costs_change_selection_and_burst_reservations(self):
        pool = pool_with_profile()
        leases = [pool.reserve(str(i), [1] * 65) for i in range(3)]
        self.assertEqual([lease.prefill.config.id for lease in leases], ["p1", "p1", "p0"])
        self.assertEqual(leases[1].decision["candidates"][0]["queue_us"], 360)
        # Completion releases both cost ledgers, while keeping transfer ownership.
        leases[0].finish_prefill()
        self.assertEqual(pool.prefills[1].profile_reserved_us, 360)
        self.assertEqual(pool.prefills[1].inflight, 2)
        for lease in leases:
            lease.release()
            lease.release()
        self.assertTrue(all(w.reserved_us == w.profile_reserved_us == w.unprofiled_pending == w.inflight == 0
                            for w in pool.prefills))

    def test_warm_worker_queue_crosses_idle_recompute_cost(self):
        pool = pool_with_profile()
        warm = pool.prefills[0]
        warm.blocks = set(prefix_keys([1] * 65, 16, "0"))
        warm.cache_ready = True
        a = pool.reserve("warm", [1] * 65)
        b = pool.reserve("warm-again", [1] * 65)
        c = pool.reserve("spill", [1] * 65)
        self.assertEqual([l.prefill.config.id for l in (a, b, c)], ["p0", "p0", "p1"])
        self.assertEqual(c.decision["cost_model"], "profile")
        for lease in (a, b, c):
            lease.release()

    def test_one_ineligible_profile_falls_back_for_the_whole_decision(self):
        for condition, expected in (("restart", "engine_changed"), ("range", "outside_profile_grid"),
                                    ("expired", "profile_expired")):
            with self.subTest(condition=condition):
                pool = pool_with_profile()
                if condition == "restart":
                    pool.prefills[1].engine_id = "replacement"
                elif condition == "expired":
                    pool.cost_model.profile.created_unix_s -= 86401
                lease = pool.reserve("fallback", [1] * (300 if condition == "range" else 65))
                self.assertEqual(lease.decision["cost_model"], "static")
                self.assertEqual(lease.prefill.config.id, "p0")
                self.assertIn(expected, lease.decision["cost_fallback"].values())
                lease.release()
                self.assertTrue(all(w.unprofiled_pending == 0 for w in pool.prefills))

    def test_uncovered_pending_work_prevents_profile_ranking_until_finished(self):
        pool = pool_with_profile()
        large = pool.reserve("uncovered", [1] * 300)
        small = pool.reserve("small", [1] * 65)
        self.assertEqual(small.decision["cost_model"], "static")
        self.assertEqual(small.decision["cost_fallback"], {"p0": "unprofiled_pending_work"})
        large.finish_prefill()
        next_lease = pool.reserve("covered", [1] * 65)
        self.assertEqual(next_lease.decision["cost_model"], "profile")
        for lease in (large, small, next_lease):
            lease.release()

    def test_malformed_and_incompatible_profiles_rejected(self):
        raw = profile().model_dump()
        raw["workers"][0]["points"].pop()
        with self.assertRaises(ValueError):
            CostProfile.model_validate(raw)
        with self.assertRaises(ValueError):
            PrefillCostModel(profile(), config(model="another-model"))
        raw = profile().model_dump()
        raw["workers"][0]["points"][0]["samples_us"][0] = True
        with self.assertRaises(ValueError):
            CostProfile.model_validate(raw)


class ProfileHTTPTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.calls = []
        self.cached = {}
        self.bad_usage = False
        self.busy = False
        self.transport = httpx.MockTransport(self.backend)

    async def backend(self, request):
        host, path = request.url.host, request.url.path
        if path == "/health":
            return httpx.Response(200)
        if path == "/version":
            return httpx.Response(200, json={"version": "0.27.1"})
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "fixture"}]})
        if path == "/query":
            return httpx.Response(200, json={"0": {"engine_id": "engine-" + host[1:]}})
        if path == "/metrics":
            return httpx.Response(200, text=f"vllm:num_requests_running {int(self.busy)}\n"
                                           "vllm:num_requests_waiting 0\n")
        if path == "/tokenize":
            return httpx.Response(200, json={"tokens": [1, 2, 3]})
        if path == "/v1/completions":
            body = json.loads(request.content)
            self.calls.append((host, body))
            tokens = body["prompt"]
            key = host, body.get("cache_salt")
            previous = self.cached.get(key, [])
            common = 0
            for a, b in zip(previous, tokens):
                if a != b:
                    break
                common += 1
            hit = min(common, len(tokens) - 1) // 16 * 16
            self.cached[key] = tokens
            return httpx.Response(200, json={"choices": [{"text": "ok"}], "usage": {
                "prompt_tokens": len(tokens), "completion_tokens": 1,
                "prompt_tokens_details": {"cached_tokens": hit if not self.bad_usage else None}}})
        raise AssertionError(str(request.url))

    async def test_collection_controls_cache_and_preserves_samples(self):
        result = await collect_profile(config(), "representative text", [1, 33], [0, 32], 3,
                                       transport=self.transport)
        self.assertEqual([w.engine_id for w in result.workers], ["engine-p0", "engine-p1"])
        self.assertTrue(all(len(p.samples_us) == 3 for w in result.workers for p in w.points))
        self.assertTrue(all("kv_transfer_params" not in body for _, body in self.calls))
        self.assertEqual(len({body["cache_salt"] for _, body in self.calls}), 32)
        self.assertNotIn("representative text", result.model_dump_json())
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "profile.json").write_text(result.model_dump_json(), encoding="utf-8")
            (path / "config.json").write_text(config(cost_profile="profile.json").model_dump_json(),
                                               encoding="utf-8")
            loaded = GatewayConfig.load(path / "config.json")
            self.assertEqual(Pool(loaded).cost_model.profile, result)

    async def test_collection_rejects_busy_or_unverifiable_cache_hits(self):
        for condition in ("busy", "bad_usage"):
            with self.subTest(condition=condition):
                self.busy = condition == "busy"
                self.bad_usage = condition == "bad_usage"
                with self.assertRaises(ValueError):
                    await collect_profile(config(), "text", [1], [0], 3, transport=self.transport)

    async def test_profile_selects_worker_through_the_serving_endpoint(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "profile.json"
            path.write_text(profile().model_dump_json(), encoding="utf-8")
            app = create_app(config(cost_profile=str(path)), transport=self.transport)
            async with app.router.lifespan_context(app):
                for _ in range(50):
                    if app.state.pool.ready():
                        break
                    await asyncio.sleep(0.01)
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://gateway") as client:
                    with self.assertLogs("pdserve.requests", level="INFO") as records:
                        response = await client.post("/v1/completions", json={
                            "model": "fixture", "prompt": [1] * 65, "max_tokens": 1})
                    self.assertEqual(response.status_code, 200, response.text)
                    self.assertEqual(response.headers["x-pd-prefill"], "p1")
                    route = next(json.loads(r.getMessage()) for r in records.records
                                 if json.loads(r.getMessage())["event"] == "route")
                    self.assertEqual(route["decision"]["cost_model"], "profile")
                    self.assertTrue(all(w.profile_reserved_us == w.unprofiled_pending == w.inflight == 0
                                        for w in app.state.pool.prefills))


if __name__ == "__main__":
    unittest.main()
