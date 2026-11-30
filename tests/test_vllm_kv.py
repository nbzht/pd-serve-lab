from argparse import Namespace
from importlib.util import find_spec
from threading import Thread
import unittest
from unittest.mock import patch

from pdserve import mooncake_smoke
from pdserve.mooncake_smoke import BYTES, FAILURES, TRANSFERS, metrics_values, transfer_delta
from pdserve.placement import PlacementRouter
from pdserve.vllm_kv import Batch, END_SEQUENCE, ReplayClient, VllmKvFeed, block_id


def block_event(kind, *hashes, **options):
    fields = {"block_size": 16} if kind == "BlockStored" else {}
    return {"type": kind, "block_hashes": list(hashes), "medium": "GPU", "group_idx": 0} | fields | options


def batch(seq, *events):
    return Batch(seq, bytes([seq]), list(events))


class RecordedReplay:
    def __init__(self, batches):
        self.batches = batches
        self.starts = []

    def fetch(self, start):
        self.starts.append(start)
        return [item for item in self.batches if item.sequence >= start]


class KvFeedTests(unittest.TestCase):
    def setUp(self):
        self.router = PlacementRouter(100)
        self.recording = RecordedReplay([])
        self.feed = VllmKvFeed(self.router, self.recording, worker_id="p0", namespace="m", block_tokens=16)

    def route(self, now):
        return self.router.route({"request_id": "r", "namespace": "m", "at_us": now,
                                  "prompt_tokens": 33, "block_tokens": 16, "prefix": ["b:61", "b:62"]})

    def sync(self, now):
        return self.feed.sync(at_us=now, queue_us=0)

    def test_snapshots_then_replay_deltas_update_actual_placement(self):
        self.assertEqual(self.sync(0), {"sequence": None, "gpu_blocks": 0})
        self.recording.batches.append(batch(0, block_event("BlockStored", b"a", b"b")))
        self.assertEqual(self.sync(1), {"sequence": 0, "gpu_blocks": 2})
        self.assertEqual(self.route(1)["candidates"][0]["reused_tokens"]["gpu"], 32)
        self.recording.batches.append(batch(1, block_event("BlockRemoved", b"b")))
        self.sync(2)
        self.assertEqual(self.route(2)["candidates"][0]["reused_tokens"]["gpu"], 16)
        self.recording.batches.append(batch(2, {"type": "AllBlocksCleared"},
                                            block_event("BlockStored", b"a", locality="REMOTE")))
        self.sync(3)
        self.assertEqual(self.route(3)["candidates"][0]["reused_tokens"]["gpu"], 0)
        self.assertEqual(self.recording.starts, [0, 0, 0, 1])

    def test_replay_gap_or_restart_fences_worker_and_keeps_valid_anchor(self):
        anchor = batch(0, block_event("BlockStored", b"a"))
        self.recording.batches = [anchor]
        self.sync(1)
        self.recording.batches = [anchor, batch(2, block_event("BlockStored", b"b"))]
        with self.assertRaisesRegex(ValueError, "sequence gap"):
            self.sync(2)
        self.assertEqual(self.route(2)["excluded"], {"p0": "not_ready"})
        self.recording.batches = [anchor, batch(1), batch(2, block_event("BlockStored", b"b"))]
        self.sync(3)
        self.assertEqual(self.route(3)["candidates"][0]["reused_tokens"]["gpu"], 32)
        self.recording.batches = [Batch(2, b"restarted", [])]
        with self.assertRaisesRegex(ValueError, "anchor changed or expired"):
            self.sync(4)
        self.assertIsNone(self.route(4)["worker_id"])

    def test_mixed_group_and_evicted_initial_history_fail_closed(self):
        self.recording.batches = [batch(1)]
        with self.assertRaisesRegex(ValueError, "sequence gap at 0"):
            self.sync(1)
        self.recording.batches = [batch(0, block_event("BlockStored", b"a", group_idx=1))]
        with self.assertRaisesRegex(ValueError, "single KV-cache group"):
            self.sync(2)
        self.assertIsNone(self.route(2)["worker_id"])
        self.assertNotEqual(block_id(b"\x01"), block_id(1))


@unittest.skipUnless(find_spec("zmq") and find_spec("msgspec"), "install pyzmq and msgspec for wire test")
class ReplayWireTests(unittest.TestCase):
    def test_dealer_reads_zero_sequence_and_empty_topic_marker(self):
        import msgspec
        import zmq

        context = zmq.Context.instance()
        with context.socket(zmq.ROUTER) as server:
            server.setsockopt(zmq.LINGER, 0)
            server.setsockopt(zmq.RCVTIMEO, 2000)
            port = server.bind_to_random_port("tcp://127.0.0.1")
            received = []

            def publish():
                identity, delimiter, start = server.recv_multipart()
                received.append((delimiter, start))
                payload = msgspec.msgpack.encode([1.0, [block_event("BlockStored", b"a")], 0])
                server.send_multipart([identity, b"", b"pd-kv", bytes(8), payload])
                server.send_multipart([identity, b"", b"", END_SEQUENCE, b""])

            thread = Thread(target=publish)
            thread.start()
            try:
                batches = ReplayClient(f"tcp://127.0.0.1:{port}", "pd-kv", timeout=2).fetch(0)
            finally:
                thread.join()
        self.assertEqual(received, [(b"", bytes(8))])
        self.assertEqual(batches[0].events[0]["block_hashes"], [b"a"])


class MooncakeEvidenceTests(unittest.TestCase):
    def test_metric_deltas_evidence_requires_real_observed_bytes(self):
        before = metrics_values(f'{BYTES}{{engine="0"}} 1024\n{TRANSFERS} 1\n')
        after = metrics_values(f'{BYTES}{{engine="0"}} 3.072e3\n{TRANSFERS} 2\n{FAILURES[0]} 0\n')
        diff = transfer_delta(before, after)
        self.assertEqual((diff[BYTES], diff[TRANSFERS], diff[FAILURES[0]]), (2048, 1, 0))
        with self.assertRaisesRegex(ValueError, "reset"):
            transfer_delta(after, before)
        with self.assertRaisesRegex(ValueError, "invalid Mooncake counter"):
            metrics_values(f"{BYTES} NaN\n")

    def test_smoke_dispatches_after_observing_the_live_feed(self):
        args = Namespace(block_tokens=16, kv_replay="ipc://prefill", topic="pd-kv", timeout=2,
                         prefill="http://p", decode="http://d", proxy="http://proxy", model="fixture")
        recording = RecordedReplay([])
        raw_hashes = [b"a", b"b", b"c", b"d", b"e"]
        dispatches = []

        def answer(proxy, model, tokens, timeout):
            self.assertEqual((proxy, model), (args.proxy, args.model))
            dispatches.append(len(tokens))
            if len(dispatches) == 1:
                recording.batches.append(batch(0, block_event("BlockStored", *raw_hashes[:3])))
            return {"prompt_tokens": len(tokens), "output_tokens": 4}

        with (patch.object(mooncake_smoke, "ReplayClient", return_value=recording),
              patch.object(mooncake_smoke, "prefix_hashes", return_value=list(map(block_id, raw_hashes))),
              patch.object(mooncake_smoke, "completion", side_effect=answer),
              patch.object(mooncake_smoke, "fetch_metrics", side_effect=[{}, {BYTES: 8192, TRANSFERS: 1}])):
            evidence = mooncake_smoke.smoke(args)
        self.assertEqual(dispatches, [49, 81])
        self.assertEqual(evidence["cold"]["decision"]["candidates"][0]["reused_tokens"]["gpu"], 0)
        self.assertEqual(evidence["warm"]["decision"]["candidates"][0]["reused_tokens"]["gpu"], 48)
        self.assertEqual(evidence["transfer_delta"][BYTES], 8192)


if __name__ == "__main__":
    unittest.main()
