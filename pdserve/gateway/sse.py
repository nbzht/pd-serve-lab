"""Incremental completion SSE framing; bytes are not token boundaries."""

import json
import re


NEWLINE = re.compile(rb"\r\n|\r(?!$)|\n")


class StreamProtocolError(ValueError):
    pass


class CompletionSSE:
    def __init__(self, max_frame_bytes=1024 * 1024):
        self.limit = max_frame_bytes
        self.pending = b""
        self.lines = []
        self.frame_bytes = 0
        self.done = False

    def feed(self, chunk):
        self.pending += chunk
        position = 0
        while match := NEWLINE.search(self.pending, position):
            line = self.pending[position:match.start()]
            self.frame_bytes += match.end() - position
            position = match.end()
            if self.frame_bytes > self.limit:
                raise StreamProtocolError("decoder SSE frame exceeds size limit")
            if line:
                self.lines.append(line)
                continue
            lines, self.lines = self.lines, []
            self.frame_bytes = 0
            if lines:
                yield self.parse(lines)
        self.pending = self.pending[position:]
        if self.frame_bytes + len(self.pending) > self.limit:
            raise StreamProtocolError("decoder SSE frame exceeds size limit")

    def parse(self, lines):
        data = []
        for line in lines:
            field, _, value = line.partition(b":")
            if field == b"data":
                data.append(value[1:] if value.startswith(b" ") else value)
        wire = b"\n".join(lines) + b"\n\n"
        if not data:
            return wire, None, False
        if self.done:
            raise StreamProtocolError("decoder sent data after DONE")
        value = b"\n".join(data)
        if value == b"[DONE]":
            self.done = True
            return wire, None, True
        try:
            payload = json.loads(value)
        except (ValueError, UnicodeError) as exc:
            raise StreamProtocolError("invalid decoder SSE JSON") from exc
        if (not isinstance(payload, dict) or "error" in payload
                or not isinstance(payload.get("choices", []), list)
                or any(not isinstance(c, dict) or not isinstance(c.get("text", ""), str)
                       for c in payload.get("choices", []))):
            raise StreamProtocolError("invalid decoder completion event")
        return wire, payload, False

    def finish(self):
        # A trailing CR is a valid SSE line delimiter; feed a synthetic LF
        # solely to finish that delimiter, never to invent a missing frame.
        if self.pending.endswith(b"\r"):
            yield from self.feed(b"\n")
        if self.pending or self.lines or not self.done:
            raise StreamProtocolError("decoder stream ended before complete DONE")
