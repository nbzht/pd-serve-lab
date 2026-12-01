"""Bounded interpolation of isolated prefill HTTP measurements.

These are per-worker service estimates, not GPU timings or a batching model.
Profiles are tied to the measured engine instance and never extrapolated.
"""

from bisect import bisect_left
import json
import hashlib
import math
from pathlib import Path
from statistics import median
from time import time
from typing import Annotated, Literal

from pydantic import Field, model_validator

from .config import PositiveInt, StrictModel


class CostPoint(StrictModel):
    uncached_tokens: PositiveInt
    cached_tokens: Annotated[int, Field(ge=0)]
    samples_us: list[Annotated[int, Field(gt=0, le=3_600_000_000)]] = Field(min_length=3, max_length=100)


class WorkerProfile(StrictModel):
    worker_id: str = Field(min_length=1)
    engine_id: str = Field(min_length=1)
    points: list[CostPoint] = Field(min_length=1, max_length=4096)

    @model_validator(mode="after")
    def rectangular_grid(self):
        coordinates = {(p.uncached_tokens, p.cached_tokens) for p in self.points}
        width = len({x for x, _ in coordinates})
        height = len({y for _, y in coordinates})
        if len(coordinates) != len(self.points) or len(coordinates) != width * height:
            raise ValueError("cost points must form a complete grid without duplicates")
        return self


class CostProfile(StrictModel):
    schema_version: Literal[1] = 1
    kind: Literal["isolated-prefill-http"] = "isolated-prefill-http"
    model: str = Field(min_length=1)
    vllm_release: str = Field(min_length=1)
    block_tokens: PositiveInt
    created_unix_s: float = Field(gt=0, allow_inf_nan=False)
    workers: list[WorkerProfile] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_workers(self):
        if len({w.worker_id for w in self.workers}) != len(self.workers):
            raise ValueError("duplicate cost-profile worker")
        if any(p.cached_tokens % self.block_tokens for w in self.workers for p in w.points):
            raise ValueError("cached_tokens must be block aligned")
        return self


def bracket(axis, value):
    index = bisect_left(axis, value)
    if index < len(axis) and axis[index] == value:
        return [(value, 1.0)]
    if index == 0 or index == len(axis):
        return None
    lo, hi = axis[index - 1:index + 1]
    fraction = (value - lo) / (hi - lo)
    return [(lo, 1 - fraction), (hi, fraction)]


class PrefillCostModel:
    def __init__(self, profile, config):
        if (profile.model, profile.vllm_release, profile.block_tokens) != (
                config.model, config.vllm_release, config.block_tokens):
            raise ValueError("cost profile model, vLLM version or block size differs from gateway")
        self.profile = profile
        self.profile_id = hashlib.sha256(profile.model_dump_json().encode()).hexdigest()
        self.max_age_s = config.cost_profile_max_age_s
        self.workers = {}
        for worker in profile.workers:
            points = {(p.uncached_tokens, p.cached_tokens): p.samples_us for p in worker.points}
            self.workers[worker.worker_id] = (worker.engine_id, points,
                                            sorted({x for x, _ in points}), sorted({y for _, y in points}))

    @classmethod
    def load(cls, path, config):
        raw = Path(path).read_bytes()
        if len(raw) > 2 * 1024 * 1024:
            raise ValueError("cost profile exceeds 2 MiB")
        return cls(CostProfile.model_validate(json.loads(raw)), config)

    def estimate(self, worker, prompt_tokens, cached_tokens, *, now=None):
        age = (time() if now is None else now) - self.profile.created_unix_s
        if age < 0:
            return None, "profile_from_future"
        if age > self.max_age_s:
            return None, "profile_expired"
        entry = self.workers.get(worker.config.id)
        if entry is None:
            return None, "worker_not_profiled"
        engine, points, xs, ys = entry
        if worker.engine_id != engine:
            return None, "engine_changed"
        bx = bracket(xs, prompt_tokens - cached_tokens)
        by = bracket(ys, cached_tokens)
        if bx is None or by is None:
            return None, "outside_profile_grid"
        # The range describes observed sample variability, not a confidence bound.
        cells = [(points[x, y], wx * wy) for x, wx in bx for y, wy in by]
        return {"prefill_us": math.ceil(sum(median(values) * weight for values, weight in cells)),
                "sample_min_us": math.ceil(sum(min(values) * weight for values, weight in cells)),
                "sample_max_us": math.ceil(sum(max(values) * weight for values, weight in cells))}, None
