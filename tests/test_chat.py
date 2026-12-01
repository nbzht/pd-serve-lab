import asyncio
from contextlib import suppress
import json
import unittest

try:
    import httpx
    import test_gateway as gateway_tests
except ImportError as exc:
    raise unittest.SkipTest("install .[serve] for chat tests") from exc


class ChatTests(unittest.IsolatedAsyncioTestCase):
    asyncTearDown = gateway_tests.GatewayTests.asyncTearDown
    assert_released = gateway_tests.GatewayTests.assert_released

    async def asyncSetUp(self):
        self.tokenizations = []
        self.rendered = [101, 102] + [7] * 63
        await gateway_tests.GatewayTests.asyncSetUp(self)

    async def backend(self, request):
        if request.url.path == "/tokenize":
            self.tokenizations.append(json.loads(request.content))
            if self.mode == "template_error":
                return httpx.Response(400, json={"error": {"message": "private template detail"}})
            return httpx.Response(200, json={"tokens": self.rendered})
        if (request.url.path == "/v1/completions" and request.url.host.startswith("d")
                and self.mode in ("success", "truncated")):
            body = json.loads(request.content)
            self.calls.append((request.url.host, body, request.headers["x-request-id"]))
            usage = {"prompt_tokens": 65, "completion_tokens": 2, "total_tokens": 67}
            if body["stream"]:
                payloads = [{"choices": [{"index": 0, "text": "你", "finish_reason": None}]},
                            {"choices": [{"index": 0, "text": "好", "finish_reason": "stop"}]}]
                if body.get("stream_options", {}).get("include_usage"):
                    payloads.append({"choices": [], "usage": usage})
                wire = b"".join(b"data: " + json.dumps(p, ensure_ascii=False).encode() + b"\r\n\r\n"
                                for p in payloads)
                if self.mode != "truncated":
                    wire += b"data: [DONE]\r\n\r\n"
                chunks = [wire[i:i + 7] for i in range(0, len(wire), 7)]
            else:
                chunks = [json.dumps({"id": "backend-private-id", "choices": [{"index": 0,
                    "text": "你好", "finish_reason": "stop"}], "usage": usage}).encode()]
            stream = gateway_tests.BodyStream(chunks)
            self.streams.append(stream)
            return httpx.Response(200, stream=stream)
        return await gateway_tests.GatewayTests.backend(self, request)

    async def send_chat(self, **changes):
        return await self.client.post("/v1/chat/completions", json={"model": "fixture", "messages": [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "First answer"},
            {"role": "user", "content": [{"type": "text", "text": "Follow-up"}]}], **changes})

    async def test_chat_renders_once_and_hands_off_identical_token_ids(self):
        with self.assertLogs("pdserve.requests", level="INFO") as records:
            response = await self.send_chat(max_completion_tokens=17)
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["object"], "chat.completion")
        self.assertEqual(result["id"], "chatcmpl-" + response.headers["x-request-id"])
        self.assertEqual(result["choices"][0]["message"], {"role": "assistant", "content": "你好"})
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.assertEqual(result["usage"]["total_tokens"], 67)
        self.assertEqual(len(self.tokenizations), 1)
        rendering = self.tokenizations[0]
        self.assertEqual(len(rendering["messages"]), 4)
        self.assertTrue(rendering["add_generation_prompt"])
        self.assertFalse(rendering["add_special_tokens"])
        self.assertFalse(rendering["continue_final_message"])
        p, d = sorted(self.calls, reverse=True)
        self.assertEqual(p[1]["prompt"], self.rendered)
        self.assertEqual(d[1]["prompt"], self.rendered)
        self.assertEqual((p[1]["max_tokens"], d[1]["max_tokens"]), (1, 17))
        self.assertTrue(all("messages" not in body and "max_completion_tokens" not in body
                            for _, body, _ in self.calls))
        terminal = next(json.loads(r.getMessage()) for r in records.records
                        if json.loads(r.getMessage())["event"] == "request_end")
        self.assertEqual(terminal["api"], "chat.completions")
        self.assertIsNone(terminal["first_content_s"])
        self.assertNotIn("Follow-up", "".join(records.output))
        self.assert_released()

    async def test_stream_role_content_usage_and_one_identity(self):
        response = await self.send_chat(stream=True, stream_options={"include_usage": True})
        self.assertEqual(response.status_code, 200, response.text)
        frames = [line[6:] for line in response.text.splitlines() if line.startswith("data: ")]
        self.assertEqual(frames.pop(), "[DONE]")
        events = [json.loads(line) for line in frames]
        self.assertEqual(events[0]["choices"][0]["delta"]["role"], "assistant")
        self.assertEqual("".join(c["delta"].get("content", "") for e in events for c in e["choices"]), "你好")
        self.assertEqual({e["id"] for e in events}, {"chatcmpl-" + response.headers["x-request-id"]})
        self.assertTrue(all(e["object"] == "chat.completion.chunk" for e in events))
        self.assertEqual(events[-1]["choices"], [])
        self.assertEqual(events[-1]["usage"]["completion_tokens"], 2)
        p, d = sorted(self.calls, reverse=True)
        self.assertNotIn("stream_options", p[1])
        self.assertEqual(d[1]["stream_options"], {"include_usage": True})
        self.assert_released()

    async def test_unsupported_semantics_fail_before_dispatch(self):
        for change in ({"tools": []}, {"cache_salt": "salt"}, {"messages": []},
                       {"max_tokens": 1, "max_completion_tokens": 1},
                       {"stream_options": {"include_usage": True}},
                       {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]}):
            with self.subTest(change=change):
                self.assertEqual((await self.send_chat(**change)).status_code, 400)
                self.assertEqual(self.calls, [])
                self.assertEqual(self.tokenizations, [])
                self.assert_released()

    async def test_template_rejection_and_token_limit_leave_no_reservations(self):
        self.mode = "template_error"
        response = await self.send_chat()
        self.assertEqual(response.status_code, 400)
        self.assertNotIn("private template detail", response.text)
        self.mode = "success"
        self.cfg.max_prompt_tokens = 64
        self.assertEqual((await self.send_chat()).status_code, 400)
        self.assertEqual(self.calls, [])
        self.assert_released()

    async def test_chat_stream_failure_never_claims_done(self):
        for mode in ("truncated", "prefill_wait"):
            with self.subTest(mode=mode):
                self.mode = mode
                response = await self.send_chat(stream=True)
                self.assertIn('"error"', response.text)
                self.assertNotIn("[DONE]", response.text)
                self.assert_released()

    async def test_chat_disconnect_cancels_the_owned_handoff(self):
        self.mode = "wait"
        task = asyncio.create_task(self.send_chat(stream=True))
        await asyncio.wait_for(self.started.wait(), 1)
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        self.assert_released()
