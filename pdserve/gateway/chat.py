"""Text-chat response framing over one tokenized completion handoff.

Chat templating is delegated to vLLM. Tool and reasoning parsers are outside
this adapter's contract; it exposes the decoder's generated text unchanged.
"""

import json
from time import time

from .backend import BackendError
from .sse import StreamProtocolError


def event(payload):
    return b"data: " + json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode() + b"\n\n"


class ChatResponse:
    def __init__(self, request_id, model, *, include_usage=False):
        self.identity = {"id": "chatcmpl-" + request_id, "created": int(time()), "model": model}
        self.include_usage = include_usage

    def buffered(self, payload):
        choices = payload.get("choices")
        if (not isinstance(choices, list) or len(choices) != 1
                or not isinstance(choices[0], dict) or not isinstance(choices[0].get("text"), str)
                or choices[0].get("index", 0) != 0):
            raise BackendError("decoder returned invalid text completion for chat")
        choice = choices[0]
        result = {**self.identity, "object": "chat.completion", "choices": [{"index": 0,
                  "message": {"role": "assistant", "content": choice["text"]},
                  "finish_reason": choice.get("finish_reason"), "logprobs": None}]}
        if "usage" in payload:
            result["usage"] = payload["usage"]
        return json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode()

    def chunk(self, choices, usage=None):
        payload = {**self.identity, "object": "chat.completion.chunk", "choices": choices}
        if self.include_usage:
            payload["usage"] = usage
        return event(payload)

    def start(self):
        return self.chunk([{"index": 0, "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None, "logprobs": None}])

    def convert(self, payload):
        choices = payload.get("choices")
        if (not isinstance(choices, list) or len(choices) > 1
                or any(c.get("index", 0) != 0 or not isinstance(c.get("text"), str) for c in choices)):
            raise StreamProtocolError("decoder returned invalid chat choice count or index")
        if not choices:
            return self.chunk([], payload.get("usage")) if self.include_usage else b""
        choice = choices[0]
        return self.chunk([{"index": 0, "delta": {"content": choice.get("text", "")},
                            "finish_reason": choice.get("finish_reason"), "logprobs": None}],
                           payload.get("usage"))
