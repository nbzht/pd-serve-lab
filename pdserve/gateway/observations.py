"""Bounded, content-free request observations in the gateway's clock domain."""

import json
from time import monotonic

from prometheus_client import Counter, Histogram


STAGES = {
    "tokenization": ("tokenization_start", "prompt_ready"),
    "routing": ("routing_start", "routed"),
    "queue": ("queue_start", "queue_end"),
    "prefill_http": ("prefill_dispatch", "prefill_response"),
    "decode_headers": ("decode_dispatch", "decode_headers"),
    "decode_body": ("decode_headers", "decode_eof"),
}
BUCKETS = (0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)


class RequestTrace:
    def __init__(self, request_id, model, policy, *, start=None, clock=None):
        self.clock = monotonic if clock is None else clock
        self.start = self.clock() if start is None else start
        self.request_id = request_id
        self.model = model
        self.policy = policy
        self.api = "completions"
        self.stream = None
        self.prompt_tokens = None
        self.completion_tokens = None
        self.prefill = None
        self.decode = None
        self.prefill_epoch = None
        self.execution = None
        self.marks = {}
        self.finished = False

    def mark(self, name):
        if name not in self.marks and not self.finished:
            self.marks[name] = self.clock() - self.start

    def observe_completion(self, payload):
        # SSE records may contain zero, one or several tokens. Do not turn
        # network chunk counts into token counts or fabricate TPOT samples.
        if self.stream and any(choice.get("text") for choice in payload.get("choices", [])
                               if isinstance(choice, dict) and isinstance(choice.get("text"), str)):
            self.mark("first_content")
        usage = payload.get("usage")
        if isinstance(usage, dict):
            count = usage.get("completion_tokens")
            if type(count) is int and count >= 0:
                self.completion_tokens = count

    def finish(self, outcome):
        if self.finished:
            return None
        self.mark("terminal")
        self.finished = True
        durations = {stage: self.marks[end] - self.marks[begin]
                     for stage, (begin, end) in STAGES.items()
                     if begin in self.marks and end in self.marks}
        return {"schema_version": 1, "event": "request_end", "request_id": self.request_id,
                "model": self.model, "policy": self.policy, "api": self.api,
                "stream": self.stream, "outcome": outcome,
                "prefill": self.prefill, "decode": self.decode, "prefill_epoch": self.prefill_epoch,
                "execution": self.execution,
                "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
                "elapsed_s": self.marks["terminal"], "first_content_s": self.marks.get("first_content"),
                "offsets_us": {name: round(value * 1_000_000) for name, value in self.marks.items()},
                "durations_s": durations}


class RequestMetrics:
    def __init__(self, registry, logger):
        self.logger = logger
        self.requests = Counter("pdserve_requests_total", "Finished completion requests by outcome",
                                ["outcome"], registry=registry)
        self.duration = Histogram("pdserve_request_seconds", "Gateway request duration, including rejection",
                                  registry=registry, buckets=BUCKETS)
        self.first_content = Histogram("pdserve_stream_first_content_seconds",
                                       "Gateway-observed time to first nonempty SSE completion text",
                                       ["outcome"], registry=registry, buckets=BUCKETS)
        self.stage = Histogram("pdserve_stage_seconds", "Observed HTTP and gateway stage durations",
                               ["stage", "outcome"], registry=registry, buckets=BUCKETS)

    def finish(self, trace, outcome):
        record = trace.finish(outcome)
        if record is None:
            return
        self.requests.labels(outcome).inc()
        self.duration.observe(record["elapsed_s"])
        if record["first_content_s"] is not None:
            self.first_content.labels(outcome).observe(record["first_content_s"])
        for stage, duration in record["durations_s"].items():
            self.stage.labels(stage, outcome).observe(duration)
        self.logger.info(json.dumps(record, separators=(",", ":")))
