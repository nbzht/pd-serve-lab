"""Summarize gateway observations without inventing client/token measurements."""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path


def duration(value, field):
    if type(value) not in (float, int) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{field} must be a finite nonnegative duration")
    return value


def distribution(values):
    ordered = sorted(values)
    return {"samples": len(ordered), **{
        f"p{percent}_ms": ordered[math.ceil(percent / 100 * len(ordered)) - 1] * 1000 if ordered else None
        for percent in (50, 95, 99)}}


def summarize_gateway_log(text):
    seen = set()
    outcomes = Counter()
    profiles = set()
    stages = defaultdict(list)
    elapsed = defaultdict(list)
    first_content = []
    streaming_successes = 0
    with_usage = 0
    ignored = 0
    for line_number, line in enumerate(text.splitlines(), 1):
        stripped = line.strip()
        if not stripped.startswith("{"):
            ignored += 1
            continue
        try:
            record = json.loads(stripped)
            if record.get("event") != "request_end":
                ignored += 1
                continue
            if type(record.get("schema_version")) is not int or record["schema_version"] != 1:
                raise ValueError("unsupported request_end schema version")
            for field in ("request_id", "outcome", "model", "policy"):
                if not isinstance(record.get(field), str) or not record[field]:
                    raise ValueError(f"{field} must be a nonempty string")
            request_id = record["request_id"]
            if request_id in seen:
                raise ValueError(f"duplicate request_id {request_id!r}")
            stream = record.get("stream")
            if stream is not None and type(stream) is not bool:
                raise ValueError("stream must be boolean or null")
            total = duration(record["elapsed_s"], "elapsed_s")
            first = record["first_content_s"]
            if first is not None:
                if stream is not True or duration(first, "first_content_s") > total:
                    raise ValueError("first content requires streaming and must precede termination")
            measured = record["durations_s"]
            if not isinstance(measured, dict):
                raise ValueError("durations_s must be an object")
            for stage, value in measured.items():
                if not stage or duration(value, stage) > total:
                    raise ValueError("stage duration exceeds request duration")
            tokens = record.get("completion_tokens")
            if tokens is not None and (type(tokens) is not int or tokens < 0):
                raise ValueError("completion_tokens must be a nonnegative integer or null")
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"line {line_number}: {exc}") from exc
        seen.add(request_id)
        profiles.add((record["model"], record["policy"]))
        outcome = record["outcome"]
        outcomes[outcome] += 1
        elapsed[outcome].append(total)
        if outcome == "success":
            streaming_successes += stream is True
            with_usage += tokens is not None
            if first is not None:
                first_content.append(first)
            for stage, value in measured.items():
                stages[stage].append(value)
    if not seen:
        raise ValueError("no request_end observations found")
    if len(profiles) != 1:
        raise ValueError("mixed model/policy profiles; report each configuration separately")
    model, policy = profiles.pop()
    successes = outcomes["success"]
    return {"schema_version": 1, "kind": "gateway_observations", "model": model, "policy": policy,
            "requests": len(seen), "outcomes": dict(sorted(outcomes.items())),
            "success_fraction": successes / len(seen), "ignored_log_lines": ignored,
            "successful_stream_requests": streaming_successes,
            "first_content_coverage": len(first_content) / streaming_successes if streaming_successes else None,
            "successful_requests_with_token_usage": with_usage,
            "gateway_first_content": distribution(first_content),
            "successful_stages": {name: distribution(values) for name, values in sorted(stages.items())},
            "elapsed_by_outcome": {name: distribution(values) for name, values in sorted(elapsed.items())},
            "measurement_scope": "gateway-observed durations; not client TTFT, GPU compute time or token TPOT",
            "limitations": ["Only terminal records in this file are counted; crashes or lost logs can omit requests.",
                            "First-content percentiles include successful streams with nonempty completion text only.",
                            "Stage intervals can overlap and decode-body time can include client backpressure.",
                            "Small sample tail percentiles are descriptive, not performance qualification."]}


def write_gateway_report(source, output):
    raw = Path(source).read_bytes()
    report = summarize_gateway_log(raw.decode("utf-8-sig"))
    report["source_sha256"] = hashlib.sha256(raw).hexdigest()
    with Path(output).open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, allow_nan=False)
        handle.write("\n")
    return report
