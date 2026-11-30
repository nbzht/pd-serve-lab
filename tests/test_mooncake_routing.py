from argparse import Namespace
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import unittest
from unittest.mock import patch

from pdserve import mooncake_routing as routing
from pdserve.vllm_kv import Batch, block_id


def token_hashes(tokens, block, *, release):
    return [block_id(sha256(bytes(tokens[:end])).digest())
            for end in range(block, len(tokens) + 1, block)]


class Publisher:
    def __init__(self):
        self.batches = []

    def fetch(self, start):
        return self.batches[start:]

    def cache(self, blocks):
        seq = len(self.batches)
        event = {"type": "BlockStored", "medium": "GPU", "group_idx": 0,
                 "block_size": 16, "block_hashes": [bytes.fromhex(block[2:]) for block in blocks]}
        self.batches.append(Batch(seq, bytes([seq]), [event]))


class RoutingTrialTests(unittest.TestCase):
    def setUp(self):
        self.publishers = {"p0": Publisher(), "p1": Publisher()}
        self.resident = {"p0": set(), "p1": set()}
        names = (routing.LOCAL_QUERIES, routing.LOCAL_HITS)
        self.counts = {"http://p0": dict.fromkeys(names, 0), "http://p1": dict.fromkeys(names, 0),
                       "http://decode": {routing.EXTERNAL_HITS: 0}}
        self.dispatches = []
        self.args = Namespace(
            prefiller=[routing.Prefiller(f"http://{worker}", worker, f"http://proxy-{worker}")
                       for worker in self.publishers],
            decode="http://decode", topic="pd-kv", model="fixture", block_tokens=16, timeout=1, vllm_release="0.34.0",
        )
        for key, replacement in (("prefix_hashes", token_hashes), ("completion", self.dispatch),
                                 ("read_metrics", self.metrics), ("version", lambda _: "0.34.0"),
                                 ("ReplayClient", lambda endpoint, *_: self.publishers[endpoint])):
            mock = patch.object(routing, key, replacement)
            mock.start()
            self.addCleanup(mock.stop)

    def metrics(self, url, timeout, names):
        return {name: self.counts[url][name] for name in names if name in self.counts[url]}

    def dispatch(self, proxy, model, tokens, timeout):
        worker = proxy.rsplit("-", 1)[-1]
        self.dispatches.append((worker, len(tokens)))
        hashes = token_hashes(tokens, 16, release="0.34.0")
        counters = self.counts[f"http://{worker}"]
        counters[routing.LOCAL_QUERIES] += len(tokens)
        counters[routing.LOCAL_HITS] += 16 * sum(h in self.resident[worker] for h in hashes)
        self.counts["http://decode"][routing.EXTERNAL_HITS] += len(tokens) - 1
        self.resident[worker].update(hashes)
        self.publishers[worker].cache(hashes)
        return {"prompt_tokens": len(tokens), "output_tokens": 4}

    def test_comparison_dispatches_to_different_workers_and_writes_evidence(self):
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()):
            output = Path(tmp) / "evidence.json"
            self.assertIsNone(routing.main([
                "--prefiller", "http://p0", "p0", "http://proxy-p0",
                "--prefiller", "http://p1", "p1", "http://proxy-p1",
                "--decode", "http://decode", "--model", "fixture", "--output", str(output),
            ]))
            evidence = json.loads(output.read_text(encoding="utf-8"))["trials"]
        self.assertEqual(self.dispatches, [("p1", 49), ("p0", 81), ("p1", 49), ("p1", 81)])
        self.assertEqual(evidence["load-only"]["decision"]["worker_id"], "p0")
        self.assertEqual(evidence["kv-aware"]["decision"]["worker_id"], "p1")
        self.assertEqual(evidence["kv-aware"]["counter_delta"]["p1"][routing.LOCAL_HITS], 48)
        self.assertEqual(evidence["kv-aware"]["counter_delta"]["decode"][routing.EXTERNAL_HITS], 80)
        self.assertEqual(evidence["load-only"]["counter_delta"]["p0"][routing.LOCAL_HITS], 0)

    def test_wrong_proxy_target_is_rejected_before_the_measured_request(self):
        original = routing.completion

        def wrong_proxy(proxy, *args):
            return original("http://proxy-p0", *args)

        with patch.object(routing, "completion", side_effect=wrong_proxy):
            with self.assertRaisesRegex(ValueError, "prime: unexpected prefill traffic on p0"):
                routing.compare(self.args)
        self.assertEqual(self.dispatches, [("p0", 49)])

    def test_missing_decoder_counter_fails_before_dispatch(self):
        self.counts["http://decode"].clear()
        with self.assertRaisesRegex(ValueError, "decode did not expose required metrics"):
            routing.compare(self.args)
        self.assertEqual(self.dispatches, [])


if __name__ == "__main__":
    unittest.main()
