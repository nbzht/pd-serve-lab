from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pdserve.__main__ import main
from pdserve.gateway_report import summarize_gateway_log


def record(request_id, **changes):
    return {"schema_version": 1, "event": "request_end", "request_id": request_id,
            "model": "fixture", "policy": "kv-aware", "stream": True, "outcome": "success",
            "elapsed_s": 1.0, "first_content_s": 0.2, "durations_s": {"prefill_http": 0.1},
            "completion_tokens": None, **changes}


def logs(*rows):
    return "\n".join(json.dumps(row) for row in rows)


class GatewayReportTests(unittest.TestCase):
    def test_rejections_and_missing_samples_do_not_improve_latency_coverage(self):
        result = summarize_gateway_log('INFO: server started\n{"event":"route"}\n' + logs(
            record("a"), record("b", first_content_s=0.4),
            record("zero", first_content_s=None, completion_tokens=0),
            record("buffered", stream=False, first_content_s=None, completion_tokens=3),
            record("reject", outcome="429", stream=None, first_content_s=None, durations_s={}),
            record("fail", outcome="stream_error", first_content_s=0.01)))
        self.assertEqual(result["requests"], 6)
        self.assertEqual(result["outcomes"], {"429": 1, "stream_error": 1, "success": 4})
        self.assertAlmostEqual(result["success_fraction"], 4 / 6)
        self.assertAlmostEqual(result["first_content_coverage"], 2 / 3)
        self.assertEqual(result["gateway_first_content"],
                         {"samples": 2, "p50_ms": 200.0, "p95_ms": 400.0, "p99_ms": 400.0})
        self.assertEqual(result["ignored_log_lines"], 2)
        self.assertEqual(result["successful_requests_with_token_usage"], 2)

    def test_no_observation_is_missing_not_zero(self):
        result = summarize_gateway_log(logs(record("a", outcome="504", first_content_s=None, durations_s={})))
        self.assertIsNone(result["gateway_first_content"]["p95_ms"])
        self.assertIsNone(result["first_content_coverage"])
        self.assertEqual(result["success_fraction"], 0)

    def test_duplicate_mixed_or_malformed_records_fail(self):
        for data in [logs(record("a"), record("a")), logs(record("a"), record("b", policy="load-only")),
                     logs(record("a", elapsed_s=float("nan"))), logs(record("a", first_content_s=2)),
                     logs(record("a", stream=False)), logs(record("a", schema_version=True)),
                     logs(record("a", completion_tokens=True)), logs(record("a", durations_s={"x": 2})),
                     '{"event":"request_end",', 'INFO: no observations']:
            with self.subTest(data=data), self.assertRaises(ValueError):
                summarize_gateway_log(data)

    def test_cli_writes_provenance_and_refuses_overwrite(self):
        with TemporaryDirectory() as directory:
            source = Path(directory) / "gateway.log"
            output = Path(directory) / "report.json"
            source.write_text(logs(record("a")), encoding="utf-8")
            with redirect_stdout(StringIO()):
                self.assertEqual(main(["gateway-report", str(source), "--output", str(output)]), 0)
            saved = json.loads(output.read_text())
            self.assertEqual(len(saved["source_sha256"]), 64)
            with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as caught:
                main(["gateway-report", str(source), "--output", str(output)])
            self.assertEqual(caught.exception.code, 2)
            self.assertEqual(json.loads(output.read_text()), saved)


if __name__ == "__main__":
    unittest.main()
