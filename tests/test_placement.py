import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from pdserve.placement import PlacementRouter


ROOT = Path(__file__).resolve().parents[1]


def snapshot(worker="warm", **changes):
    return {"type": "snapshot", "worker_id": worker, "epoch": 1, "seq": 0, "at_us": 0,
            "namespace": "model-r1", "block_tokens": 16, "queue_us": 0, "ready": True,
            "prefill_us_per_token": 10, "host_read_us_per_token": 3, "remote_read_us_per_token": 6,
            "blocks": {}} | changes


def request(**changes):
    return {"type": "route", "request_id": "req", "at_us": 20, "namespace": "model-r1",
            "block_tokens": 16, "prompt_tokens": 64, "prefix": ["a", "ab", "abc"]} | changes


def delta(seq, **changes):
    return {"type": "delta", "worker_id": "warm", "epoch": 1, "seq": seq, "at_us": seq} | changes


class PlacementTests(unittest.TestCase):
    def test_queue_cost_can_outweigh_gpu_affinity(self):
        router = PlacementRouter(100)
        router.apply(snapshot(blocks={"gpu": ["a", "ab"], "host": ["abc"]}))
        router.apply(snapshot("remote", queue_us=100, blocks={"remote": ["a", "ab", "abc"]}))
        first = router.route(request())
        self.assertEqual(first["worker_id"], "warm")
        best = first["candidates"][0]
        self.assertEqual(best["predicted_us"], 208)
        self.assertEqual(best["prefill_us"], 160)
        self.assertEqual(best["restore_us"], 48)
        self.assertEqual(best["reused_tokens"], {"gpu": 32, "host": 16, "remote": 0})
        router.apply(delta(1, queue_us=400))
        self.assertEqual(router.route(request())["worker_id"], "remote")

    def test_reuse_stops_at_a_missing_prefix_block(self):
        router = PlacementRouter(100)
        router.apply(snapshot(blocks={"gpu": ["a", "abc"], "remote": ["abc"]}))
        result = router.route(request())["candidates"][0]
        self.assertEqual(result["reused_tokens"], {"gpu": 16, "host": 0, "remote": 0})
        self.assertEqual(result["prefill_us"], 480)

    def test_prefix_cost_can_skip_slow_tiers_or_bridge_to_later_gpu_hits(self):
        router = PlacementRouter(100)
        router.apply(snapshot(host_read_us_per_token=15, blocks={"gpu": ["a"], "host": ["ab"]}))
        self.assertEqual(router.route(request())["candidates"][0]["reused_tokens"]["host"], 0)
        router.apply(delta(1, add={"gpu": ["abc"]}))
        best = router.route(request())["candidates"][0]
        self.assertEqual(best["predicted_us"], 400)
        self.assertEqual(best["reused_tokens"], {"gpu": 32, "host": 16, "remote": 0})
        router.apply(delta(2, add={"remote": ["ab"]}))
        self.assertEqual(router.route(request())["candidates"][0]["reused_tokens"]["remote"], 16)

    def test_gap_and_restart_require_a_current_authoritative_snapshot(self):
        router = PlacementRouter(100)
        router.apply(snapshot(blocks={"gpu": ["a", "ab"]}))
        self.assertEqual(router.apply(delta(2, remove={"gpu": ["a"]})), "needs_snapshot")
        self.assertEqual(router.apply(delta(1, add={"gpu": ["abc"]})), "stale")
        self.assertEqual(router.apply(snapshot(seq=1, at_us=2)), "stale")
        first = router.route(request())
        self.assertIsNone(first["worker_id"])
        self.assertEqual(first["excluded"], {"warm": "needs_snapshot"})
        self.assertEqual(router.apply(snapshot(seq=2, at_us=3, blocks={"gpu": ["a"]})), "applied")
        self.assertEqual(router.route(request())["candidates"][0]["reused_tokens"]["gpu"], 16)
        self.assertEqual(router.apply(delta(0, epoch=2, at_us=4)), "needs_snapshot")
        self.assertEqual(router.apply(snapshot(seq=3, at_us=5, blocks={"gpu": ["a"]})), "stale")
        self.assertEqual(router.apply(snapshot(epoch=2, at_us=6)), "applied")
        self.assertEqual(router.route(request())["candidates"][0]["epoch"], 2)

    def test_cache_updates_do_not_freshen_load_and_incompatible_workers_stay_excluded(self):
        router = PlacementRouter(10)
        router.apply(snapshot())
        router.apply(snapshot("foreign", namespace="model-r2", queue_us=0, at_us=20))
        router.apply(snapshot("offline", ready=False, at_us=20))
        router.apply(delta(1, at_us=19, add={"gpu": ["a", "ab"]}))
        aged = router.route(request())
        self.assertIsNone(aged["worker_id"])
        self.assertEqual(aged["excluded"], {"foreign": "incompatible_scope", "offline": "not_ready",
                                             "warm": "stale_or_future_state"})
        router.apply(delta(2, at_us=21, queue_us=1, remove={"gpu": ["a"]}))
        fresh = router.route(request(at_us=21))
        self.assertEqual(fresh["worker_id"], "warm")
        self.assertEqual(fresh["candidates"][0]["reused_tokens"]["gpu"], 0)
        self.assertIsNone(router.route(request(at_us=21, block_tokens=8))["worker_id"])

    def test_bad_update_does_not_change_inventory(self):
        router = PlacementRouter(100)
        router.apply(snapshot(blocks={"gpu": ["a"]}))
        with self.assertRaisesRegex(ValueError, "cannot add and remove"):
            router.apply(delta(1, add={"gpu": ["ab"]}, remove={"gpu": ["ab"]}))
        with self.assertRaisesRegex(ValueError, "schema_version"):
            router.apply(delta(1, schema_version=2))
        self.assertEqual(router.apply(delta(1, add={"gpu": ["ab"]})), "applied")
        with self.assertRaisesRegex(ValueError, "more full blocks"):
            router.route(request(prompt_tokens=10))
        self.assertEqual(router.route(request())["candidates"][0]["reused_tokens"]["gpu"], 32)

    def test_cli_replays_the_documented_scenario(self):
        with TemporaryDirectory() as temp:
            output = Path(temp) / "decisions.jsonl"
            command = [sys.executable, "-m", "pdserve", "route", "examples/placement-events.jsonl", "--output", str(output)]
            run = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            decisions = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
            self.assertEqual([decision["worker_id"] for decision in decisions], ["p0", "p1", "p0", "p1", None])
            self.assertEqual(decisions[2]["excluded"], {"p1": "needs_snapshot"})
            self.assertIn("4/5 requests placed", run.stdout)
            rerun = subprocess.run(command, cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(rerun.returncode, 2)
            baseline_path = Path(temp) / "baseline.jsonl"
            baseline = subprocess.run(command[:-1] + [str(baseline_path), "--policy", "load-only"],
                                      cwd=ROOT, text=True, capture_output=True)
            self.assertEqual(baseline.returncode, 0, baseline.stderr)
            baseline_rows = [json.loads(line) for line in baseline_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(baseline_rows[0]["worker_id"], "p1")
            self.assertEqual(baseline_rows[0]["policy"], "load-only")
            self.assertEqual(baseline_rows[0]["candidates"][0]["reused_tokens"], dict.fromkeys(("gpu", "host", "remote"), 0))


if __name__ == "__main__":
    unittest.main()
