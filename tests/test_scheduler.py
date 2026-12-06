import asyncio
from contextlib import suppress
import json
from time import monotonic
import unittest

import test_gateway as gateway
from pdserve.gateway.observations import RequestTrace
from pdserve.gateway.pool import Overloaded, Pool, Unavailable, prefix_keys
from pdserve.gateway.scheduler import Scheduler


async def until(predicate):
    async def wait():
        while not predicate():
            await asyncio.sleep(0.001)
    await asyncio.wait_for(wait(), 1)


class SchedulerTests(unittest.IsolatedAsyncioTestCase):
    def setup_pool(self, **changes):
        self.cfg = gateway.config(**dict(max_inflight=2, max_pending=3, max_queue_wait_ms=500,
                                        prefix_wait_min_tokens=16, **changes))
        self.pool = Pool(self.cfg)
        gateway.healthy(self.pool)
        self.scheduler = Scheduler(self.pool)
        self.tasks = []

    def submit(self, name, tokens=None, deadline=None):
        trace = RequestTrace(name, "fixture", "kv-aware")
        task = asyncio.create_task(self.scheduler.acquire(name, tokens or [1] * 65,
                                   deadline or monotonic() + 2, trace))
        self.tasks.append(task)
        return task

    async def asyncTearDown(self):
        for task in self.tasks:
            task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)
        for lease in list(self.pool.leases.values()):
            lease.release()
        self.assertEqual(self.scheduler.pending, [])
        self.assertTrue(all(w.inflight == 0 and w.reserved_us == 0 and w.unprofiled_pending == 0
                            for w in self.pool.prefills + self.pool.decodes))

    async def test_bounded_fifo_and_reroute_on_dispatch(self):
        self.setup_pool()
        self.cfg.max_inflight = 1
        first = await self.submit("first")
        a, b, c = [self.submit(name) for name in ("a", "b", "c")]
        await until(lambda: len(self.scheduler.pending) == 3)
        with self.assertRaises(Overloaded):
            await self.submit("full")
        self.assertEqual(sum(w.inflight for w in self.pool.prefills), 1)
        first.prefill.draining = True
        first.release()
        lease_a = await a
        self.assertEqual(lease_a.prefill.config.id, "p1")
        self.assertFalse(b.done())
        self.assertFalse(c.done())
        lease_a.release()
        (await b).release()
        (await c).release()

    async def test_worker_observation_can_unblock_without_lease_release(self):
        self.setup_pool()
        self.pool.decodes[0].observed_requests = 16
        task = self.submit("waiting")
        await until(lambda: len(self.scheduler.pending) == 1)
        self.assertEqual(len(self.pool.leases), 0)
        self.pool.decodes[0].observed_requests = 0
        self.pool.notify()
        (await task).release()

    async def test_prefill_http_success_does_not_invent_cache_residency(self):
        self.setup_pool(prefix_wait_ms=200)
        first = await self.submit("first")
        task = self.submit("shared")
        await until(lambda: len(self.scheduler.pending) == 1)
        first.finish_prefill()
        await asyncio.sleep(0.01)
        self.assertFalse(task.done())
        self.assertEqual(len(self.pool.leases), 1)
        first.prefill.blocks = set(first.prefix)
        first.prefill.cache_ready = True
        self.pool.notify()
        lease = await task
        self.assertEqual(lease.prefill, first.prefill)
        self.assertEqual(lease.decision["prefix_wait"], "cache_observed")
        self.assertEqual(lease.decision["candidates"][0]["reused_tokens"]["gpu"], 64)

    async def test_epoch_change_ends_owner_wait_without_false_credit(self):
        self.setup_pool(prefix_wait_ms=300)
        first = await self.submit("first")
        task = self.submit("shared")
        await until(lambda: len(self.scheduler.pending) == 1)
        first.prefill.epoch += 1
        first.prefill.engine_id = "new-process"
        self.pool.notify()
        lease = await asyncio.wait_for(task, 0.1)
        self.assertEqual(lease.decision["prefix_wait"], "owner_lost")
        self.assertTrue(all(c["reused_tokens"]["gpu"] == 0 for c in lease.decision["candidates"]))

    async def test_cache_loss_before_capacity_release_is_rescored(self):
        self.setup_pool(prefix_wait_ms=200)
        self.cfg.max_inflight = 1
        first = await self.submit("first")
        task = self.submit("shared")
        await until(lambda: len(self.scheduler.pending) == 1)
        first.prefill.blocks = set(first.prefix)
        first.prefill.cache_ready = True
        self.pool.notify()
        await until(lambda: self.scheduler.pending[0].prefix_result == "cache_observed")
        self.assertFalse(task.done())
        # An eviction/event gap can occur between the observation that ended
        # the prefix hold and capacity becoming available. Never freeze scores.
        first.prefill.cache_ready = False
        first.prefill.blocks.clear()
        first.release()
        lease = await task
        self.assertTrue(all(c["reused_tokens"]["gpu"] == 0 for c in lease.decision["candidates"]))

    async def test_health_expiry_wakes_waiters_without_new_observations(self):
        self.setup_pool()
        self.cfg.max_inflight = 1
        self.cfg.health_ttl_s = 0.04
        await self.submit("first")
        with self.assertRaises(Unavailable):
            await asyncio.wait_for(self.submit("stale"), 0.2)

    async def test_owner_failure_ends_wait_before_budget(self):
        self.setup_pool(prefix_wait_ms=300)
        first = await self.submit("first")
        task = self.submit("shared")
        await until(lambda: len(self.scheduler.pending) == 1)
        first.release()
        lease = await asyncio.wait_for(task, 0.1)
        self.assertEqual(lease.decision["prefix_wait"], "owner_lost")

    async def test_prefix_hold_allows_unrelated_work_then_recovers_fifo_priority(self):
        self.setup_pool(prefix_wait_ms=40)
        first = await self.submit("first")
        shared = self.submit("shared")
        await until(lambda: len(self.scheduler.pending) == 1)
        unrelated = await self.submit("unrelated", [2] * 65)
        self.assertFalse(shared.done())
        later = self.submit("later", [3] * 65)
        await asyncio.sleep(0.06)
        unrelated.release()
        lease = await shared
        self.assertFalse(later.done())
        self.assertEqual(lease.decision["prefix_wait"], "budget_expired")
        self.assertTrue(all(c["reused_tokens"]["gpu"] == 0 for c in lease.decision["candidates"]))
        lease.release()
        (await later).release()
        first.release()

    async def test_queue_timeout_deadline_cancellation_and_shutdown(self):
        self.setup_pool()
        self.cfg.max_inflight = 1
        self.cfg.max_queue_wait_ms = 30
        await self.submit("first")
        with self.assertRaisesRegex(Overloaded, "wait budget"):
            await self.submit("expired")
        with self.assertRaises(TimeoutError):
            await self.submit("deadline", deadline=monotonic() + 0.01)
        task = self.submit("cancelled")
        await until(lambda: len(self.scheduler.pending) == 1)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        self.assertEqual(len(self.scheduler.pending), 0)
        task = self.submit("shutdown")
        await until(lambda: len(self.scheduler.pending) == 1)
        self.pool.closing = True
        self.pool.notify()
        with self.assertRaises(Unavailable):
            await task

    async def test_partial_shared_prefix_and_untrusted_inventory(self):
        self.setup_pool(prefix_wait_ms=200)
        first = await self.submit("first")
        # A different suffix still shares two complete, chained cache blocks.
        task = self.submit("shared", [1] * 32 + [2] * 33)
        await until(lambda: len(self.scheduler.pending) == 1)
        first.prefill.blocks = set(first.prefix)
        first.prefill.cache_ready = False
        self.pool.notify()
        await asyncio.sleep(0.01)
        self.assertFalse(task.done())
        first.finish_prefill()
        first.prefill.cache_ready = True
        self.pool.notify()
        lease = await task
        self.assertEqual(lease.decision["candidates"][0]["reused_tokens"]["gpu"], 32)


class AdmissionHTTPTests(unittest.IsolatedAsyncioTestCase):
    asyncSetUp = gateway.GatewayTests.asyncSetUp
    asyncTearDown = gateway.GatewayTests.asyncTearDown
    backend = gateway.GatewayTests.backend
    send = gateway.GatewayTests.send
    assert_released = gateway.GatewayTests.assert_released

    async def test_pending_http_request_is_cancelled_without_backend_dispatch(self):
        self.cfg.max_inflight = 1
        self.cfg.max_pending = 1
        self.cfg.max_queue_wait_ms = 500
        self.mode = "wait"
        first = asyncio.create_task(self.send())
        await self.started.wait()
        queued = asyncio.create_task(self.send())
        try:
            await until(lambda: len(self.app.state.scheduler.pending) == 1)
            self.assertEqual((await self.send()).status_code, 429)
            self.assertEqual(len(self.calls), 2)
            stats = await self.client.get("/admin/scheduler", headers={"Authorization": "Bearer admin"})
            self.assertEqual((stats.json()["accepted"], stats.json()["pending"], stats.json()["handoffs"]), (2, 1, 1))
            self.assertEqual((await self.client.get("/admin/scheduler")).status_code, 401)
            queued.cancel()
            with suppress(asyncio.CancelledError):
                await queued
            self.assertEqual(len(self.calls), 2)
            self.assertEqual(self.app.state.scheduler.pending, [])
        finally:
            first.cancel()
            queued.cancel()
            await asyncio.gather(first, queued, return_exceptions=True)
        self.assert_released()

    async def test_expiry_reports_queue_time_and_release_dispatches_next(self):
        self.cfg.max_inflight = 1
        self.cfg.max_pending = 2
        self.cfg.max_queue_wait_ms = 30
        self.mode = "wait"
        first = asyncio.create_task(self.send())
        await self.started.wait()
        try:
            with self.assertLogs("pdserve.requests", level="INFO") as logs:
                response = await self.send()
            self.assertEqual(response.status_code, 429)
            self.assertIn("wait budget", response.text)
            record = next(json.loads(r.getMessage()) for r in logs.records if '"request_end"' in r.getMessage())
            self.assertGreater(record["durations_s"]["queue"], 0)
            self.assertIsNone(record["prefill"])
            self.cfg.max_queue_wait_ms = 500
            queued = asyncio.create_task(self.send())
            await until(lambda: len(self.app.state.scheduler.pending) == 1)
            self.mode = "success"
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
            response = await queued
            self.assertEqual(response.status_code, 200)
        finally:
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
        self.assert_released()


class QueueConfigTests(unittest.TestCase):
    def test_reject_inconsistent_or_unbounded_wait_settings(self):
        for changes in ({"max_pending": 1}, {"max_queue_wait_ms": 10}, {"prefix_wait_ms": 1},
                        {"max_pending": -1}, {"max_pending": True},
                        {"max_pending": 1, "max_queue_wait_ms": 10, "prefix_wait_ms": 10},
                        {"max_pending": 1, "max_queue_wait_ms": 10, "prefix_wait_ms": 1, "policy": "load-only"}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                gateway.config(**changes)


if __name__ == "__main__":
    unittest.main()
