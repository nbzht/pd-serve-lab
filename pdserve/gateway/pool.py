"""Single-event-loop ownership of worker observations and request reservations."""

import asyncio
from dataclasses import dataclass, field
import hashlib
import pickle
from time import monotonic, time
from typing import Callable
from uuid import uuid4

from ..placement import PlacementRouter
from ..vllm_kv import block_id
from .config import WorkerConfig
from .cost import PrefillCostModel


class Unavailable(Exception):
    pass


class Overloaded(Exception):
    pass


def prefix_keys(tokens, size, seed):
    # vLLM sha256 uses pickle's protocol 5 on the qualified Python runtimes.
    parent = hashlib.sha256(pickle.dumps(seed, protocol=5)).digest()
    keys = []
    # vLLM must execute the final prompt token to produce the first output logits.
    for start in range(0, len(tokens) - size, size):
        parent = hashlib.sha256(pickle.dumps((parent, tuple(tokens[start:start + size]), None),
                                            protocol=5)).digest()
        keys.append(block_id(parent))
    return keys


@dataclass(eq=False)
class Worker:
    config: WorkerConfig
    healthy_at: float = float("-inf")
    healthy: bool = False
    draining: bool = False
    observed_requests: int = 0
    observed_running: int = 0
    observed_waiting: int = 0
    engine_id: str | None = None
    epoch: int = 0
    cache_ready: bool = False
    blocks: set[str] = field(default_factory=set)
    inflight: int = 0
    reserved_us: int = 0
    profile_reserved_us: int = 0
    unprofiled_pending: int = 0
    error: str | None = None
    generation: str = field(default_factory=lambda: uuid4().hex)
    tokenizing: int = 0
    feed: object | None = field(default=None, repr=False)

    @property
    def owned(self):
        return self.inflight + self.tokenizing

    def available(self, now, ttl):
        return self.healthy and not self.draining and now - self.healthy_at <= ttl

    @property
    def load(self):
        return max(self.inflight, self.observed_requests)


@dataclass
class Lease:
    prefill: Worker
    decode: Worker
    work_us: int
    decision: dict
    engine_id: str
    profile_work_us: int | None = None
    released: bool = False
    prefill_finished: bool = False
    prefix: tuple[str, ...] = ()
    epoch: int = 0
    on_change: Callable | None = field(default=None, repr=False)
    on_release: Callable | None = field(default=None, repr=False)

    def finish_prefill(self):
        """Release estimated compute work, retaining ownership of the handoff."""
        if not self.prefill_finished:
            self.prefill.reserved_us -= self.work_us
            if self.profile_work_us is None:
                self.prefill.unprofiled_pending -= 1
            else:
                self.prefill.profile_reserved_us -= self.profile_work_us
            self.prefill_finished = True
            if self.on_change:
                self.on_change()

    def release(self):
        if not self.released:
            self.finish_prefill()
            self.prefill.inflight -= 1
            self.decode.inflight -= 1
            self.released = True
            if self.on_release:
                self.on_release()


class Pool:
    def __init__(self, config):
        self.config = config
        self.prefills = [Worker(w) for w in config.prefills]
        self.decodes = [Worker(w) for w in config.decodes]
        self.active = 0
        self.closing = False
        self.leases = {}
        self.retired = {}
        self.changed = asyncio.Event()
        self.cost_model = PrefillCostModel.load(config.cost_profile, config) if config.cost_profile else None

    def ready(self):
        now = monotonic()
        return (not self.closing
                and any(w.available(now, self.config.health_ttl_s) for w in self.prefills)
                and any(w.available(now, self.config.health_ttl_s) for w in self.decodes))

    def enter(self):
        if not self.ready():
            raise Unavailable("the worker pool is unavailable")
        if self.active >= self.config.max_inflight + self.config.max_pending:
            raise Overloaded("gateway request capacity reached")
        self.active += 1

    def notify(self):
        for generation in [g for g, w in self.retired.items() if not w.owned]:
            del self.retired[generation]
        # A waiter takes the current event before checking state. Replacing it
        # avoids lost wakeups without making every waiter clear a shared flag.
        previous, self.changed = self.changed, asyncio.Event()
        previous.set()

    def leave(self):
        self.active -= 1
        self.notify()

    def reserve(self, request_id, tokens):
        cfg = self.config
        now = monotonic()
        if not self.ready():
            raise Unavailable("the worker pool is unavailable")
        if len(self.leases) >= cfg.max_inflight:
            raise Overloaded("gateway handoff capacity reached")
        if request_id in self.leases:
            raise ValueError("request already owns a handoff")
        decodes = [w for w in self.decodes if w.available(now, cfg.health_ttl_s)
                   and w.load < w.config.max_inflight
                   and (cfg.max_decode_waiting is None or w.observed_waiting < cfg.max_decode_waiting)]
        router = PlacementRouter(1, cfg.policy)
        keys = prefix_keys(tokens, cfg.block_tokens, cfg.hash_seed)
        for w in self.prefills:
            if not w.available(now, cfg.health_ttl_s) or w.load >= w.config.max_inflight:
                continue
            router.apply({
                "type": "snapshot", "worker_id": w.config.id, "epoch": w.epoch, "seq": 0, "at_us": 0,
                "namespace": cfg.model, "block_tokens": cfg.block_tokens, "ready": True,
                "queue_us": max(w.reserved_us, w.observed_requests * cfg.queue_us_per_request),
                "prefill_us_per_token": cfg.prefill_us_per_token, "host_read_us_per_token": 0,
                "remote_read_us_per_token": 0,
                "blocks": {"gpu": [key for key in keys if key in w.blocks] if w.cache_ready else []},
            })
        decision = router.route({"request_id": request_id, "namespace": cfg.model,
                                 "block_tokens": cfg.block_tokens, "prompt_tokens": len(tokens), "at_us": 0,
                                 "prefix": keys})
        if not decision["worker_id"] or not decodes:
            raise Overloaded("worker request capacity reached")
        estimates = {}
        reasons = {}
        profile_now = time()
        by_id = {w.config.id: w for w in self.prefills}
        for candidate in decision["candidates"]:
            worker = by_id[candidate["worker_id"]]
            prediction, reason = (self.cost_model.estimate(worker, len(tokens),
                                  candidate["reused_tokens"]["gpu"], now=profile_now) if self.cost_model
                                  else (None, "not_configured"))
            estimates[worker.config.id] = prediction
            if reason or worker.unprofiled_pending:
                reasons[worker.config.id] = reason or "unprofiled_pending_work"
        # Rank every eligible worker in the same model. A cache miss, expired
        # profile or uncovered request never makes an otherwise healthy worker
        # disappear, nor compares one worker's measured cost with another's guess.
        decision["cost_model"] = "profile" if not reasons else "static"
        decision["cost_fallback"] = reasons
        decision["cost_profile_id"] = self.cost_model.profile_id if self.cost_model else None
        for candidate in decision["candidates"]:
            candidate["static_prefill_us"] = candidate["prefill_us"]
            if not reasons:
                worker = by_id[candidate["worker_id"]]
                candidate["static_cold_prefill_us"] = candidate.pop("cold_prefill_us")
                candidate.update(estimates[worker.config.id])
                candidate["queue_us"] = max(worker.profile_reserved_us,
                                             worker.observed_requests * cfg.queue_us_per_request)
                candidate["predicted_us"] = candidate["queue_us"] + candidate["prefill_us"]
        decision["candidates"].sort(key=lambda c: (c["predicted_us"], c["worker_id"]))
        decision["worker_id"] = decision["candidates"][0]["worker_id"]
        p = next(w for w in self.prefills if w.config.id == decision["worker_id"])
        if cfg.max_decode_waiting is None:
            d = min(decodes, key=lambda w: (w.load, w.config.id))
        else:
            d = min(decodes, key=lambda w: (w.observed_waiting, w.load / w.config.max_inflight, w.config.id))
        decision["decode_plan"] = {"worker_id": d.config.id, "running": d.observed_running,
                                   "waiting": d.observed_waiting, "reserved": d.inflight,
                                   "generation": d.generation}
        work = decision["candidates"][0]["static_prefill_us"]
        prediction = estimates[p.config.id]
        profile_work = prediction["prefill_us"] if prediction is not None else None
        p.inflight += 1
        p.reserved_us += work
        if profile_work is None:
            p.unprofiled_pending += 1
        else:
            p.profile_reserved_us += profile_work
        d.inflight += 1
        def release():
            del self.leases[request_id]
            self.notify()

        lease = Lease(p, d, work, decision, p.engine_id, profile_work_us=profile_work,
                      prefix=tuple(keys), epoch=p.epoch, on_change=self.notify, on_release=release)
        self.leases[request_id] = lease
        self.notify()
        return lease
