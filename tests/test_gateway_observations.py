import json
import unittest

try:
    from pdserve.gateway.observations import RequestTrace
    from pdserve.gateway.sse import CompletionSSE, StreamProtocolError
except ImportError as exc:
    raise unittest.SkipTest("install .[serve] for gateway tests") from exc


class TraceTests(unittest.TestCase):
    def test_content_and_stages_have_one_clock_and_no_buffered_ttft(self):
        now = [10.0]
        trace = RequestTrace("r", "model", "kv-aware", clock=lambda: now[0])
        trace.stream = True
        now[0] = 10.1
        trace.mark("prefill_dispatch")
        trace.observe_completion({"choices": [{"text": ""}]})
        now[0] = 10.3
        trace.mark("prefill_response")
        trace.observe_completion({"choices": [{"text": "secret output"}]})
        now[0] = 10.8
        trace.observe_completion({"choices": [{"text": "later"}], "usage": {"completion_tokens": 9}})
        record = trace.finish("success")
        self.assertAlmostEqual(record["first_content_s"], 0.3)
        self.assertAlmostEqual(record["durations_s"]["prefill_http"], 0.2)
        self.assertEqual(record["offsets_us"]["prefill_response"], 300000)
        self.assertEqual(record["completion_tokens"], 9)
        self.assertNotIn("secret", json.dumps(record))
        self.assertIsNone(trace.finish("cancelled"))
        buffered = RequestTrace("b", "model", "kv-aware")
        buffered.stream = False
        buffered.observe_completion({"choices": [{"text": "x"}], "usage": {"completion_tokens": 2}})
        self.assertIsNone(buffered.finish("success")["first_content_s"])

    def test_missing_or_invalid_usage_is_not_a_token_count(self):
        for count in [True, -1, 1.2, "10", None]:
            trace = RequestTrace("r", "model", "kv-aware")
            trace.observe_completion({"choices": [], "usage": {"completion_tokens": count}})
            self.assertIsNone(trace.finish("success")["completion_tokens"])


class SSETests(unittest.TestCase):
    def test_every_byte_split_of_unicode_multiline_crlf_and_done(self):
        wire = (': keepalive\r\n\r\ndata: {"choices":\r\ndata: [{"text":"你好"}]}\r\n\r\n'
                'data: {"choices":[],"usage":{"completion_tokens":2}}\r\n\r\n'
                'data: [DONE]\r\n\r\n').encode()
        for split in range(len(wire) + 1):
            with self.subTest(split=split):
                parser = CompletionSSE()
                frames = list(parser.feed(wire[:split])) + list(parser.feed(wire[split:]))
                frames.extend(parser.finish())
                self.assertEqual(len(frames), 4)
                self.assertEqual(frames[1][1]["choices"][0]["text"], "你好")
                self.assertTrue(frames[-1][2])
        parser = CompletionSSE()
        frames = [frame for byte in wire for frame in parser.feed(bytes([byte]))]
        frames.extend(parser.finish())
        self.assertEqual(len(frames), 4)

    def test_cr_only_delimiters_at_eof(self):
        parser = CompletionSSE()
        frames = list(parser.feed(b'data: {"choices":[{"text":"x"}]}\r\rdata: [DONE]\r\r'))
        frames.extend(parser.finish())
        self.assertEqual(len(frames), 2)
        self.assertTrue(parser.done)

    def test_no_done_truncated_json_or_data_after_done_is_rejected(self):
        for wire in [b'data: {"choices":[]}\n\n', b'data: {bad}\n\n',
                     b'data: [DONE]\n', b'data: [DONE]\n\ndata: {"choices":[]}\n\n',
                     b'data: {"error":{"message":"bad"}}\n\n',
                     b'data: {"choices":null}\n\n', b'data: {"choices":[{"text":3}]}\n\n']:
            with self.subTest(wire=wire), self.assertRaises(StreamProtocolError):
                parser = CompletionSSE()
                list(parser.feed(wire))
                list(parser.finish())

    def test_size_limit_covers_complete_and_fragmented_frames(self):
        for chunks in [[b":" + b"x" * 40 + b"\n\n"], [b":" + b"x" * 20, b"x" * 20]]:
            with self.subTest(chunks=chunks), self.assertRaises(StreamProtocolError):
                parser = CompletionSSE(32)
                for chunk in chunks:
                    list(parser.feed(chunk))
        # The budget is per frame, not per TCP read.
        parser = CompletionSSE(32)
        self.assertEqual(len(list(parser.feed(b": heartbeat\n\n" * 10))), 10)


if __name__ == "__main__":
    unittest.main()
