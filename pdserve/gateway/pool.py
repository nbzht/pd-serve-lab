"""Single-event-loop ownership of worker observations and request reservations."""

from dataclasses import dataclass, field
import hashlib
import pickle
from time import monotonic

from ..placement import PlacementRouter
from ..vllm_kv import block_id
from .config import WorkerConfig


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


@dataclass
class Worker:
    config: WorkerConfig
    healthy_at: float = float("-inf")
    healthy: bool = False
    draining: bool = False
    observed_requests: int = 0
    engine_id: str | None = None
    epoch: int = 0
    cache_ready: bool = False
    blocks: set[str] = field(default_factory=set)
    inflight: int = 0
    reserved_us: int = 0
    error: str | None = None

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
    released: bool = False
    prefill_finished: bool = False

    def finish_prefill(self):
        """Release estimated compute work, retaining ownership of the handoff."""
        if not self.prefill_finished:
            self.prefill.reserved_us -= self.work_us
            self.prefill_finished = True

    def release(self):
        if not self.released:
            self.finish_prefill()
            self.prefill.inflight -= 1
            self.decode.inflight -= 1
            self.released = True


class Pool:
    def __init__(self, config):
        self.config = config
        self.prefills = [Worker(w) for w in config.prefills]
        self.decodes = [Worker(w) for w in config.decodes]
        self.active = 0
        self.closing = False

    def ready(self):
        now = monotonic()
        return (not self.closing
                and any(w.available(now, self.config.health_ttl_s) for w in self.prefills)
                and any(w.available(now, self.config.health_ttl_s) for w in self.decodes))

    def enter(self):
        if not self.ready():
            raise Unavailable("the worker pool is unavailable")
        if self.active >= self.config.max_inflight:
            raise Overloaded("gateway request capacity reached")
        self.active += 1

    def reserve(self, request_id, tokens):
        cfg = self.config
        now = monotonic()
        if not self.ready():
            raise Unavailable("the worker pool is unavailable")
        decodes = [w for w in self.decodes if w.available(now, cfg.health_ttl_s)
                   and w.load < w.config.max_inflight]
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
        p = next(w for w in self.prefills if w.config.id == decision["worker_id"])
        d = min(decodes, key=lambda w: (w.load, w.config.id))
        work = decision["candidates"][0]["prefill_us"]
        p.inflight += 1
        p.reserved_us += work
        d.inflight += 1
        return Lease(p, d, work, decision, p.engine_id)
