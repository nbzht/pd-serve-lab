"""Bounded, cancellation-safe waiting before any P/D handoff is reserved."""

import asyncio
from dataclasses import dataclass
from time import monotonic

from .pool import Lease, Overloaded, Unavailable, prefix_keys


@dataclass(eq=False)
class Pending:
    entered: float
    deadline: float
    owner: Lease | None
    prefix: tuple[str, ...]
    prefix_deadline: float
    prefix_result: str = "not_waited"


class Scheduler:
    def __init__(self, pool):
        self.pool = pool
        self.config = pool.config
        self.pending = []

    def resident(self, keys):
        """Best contiguous authoritative overlap, irrespective of capacity."""
        best = 0
        for worker in self.pool.prefills:
            if not worker.available(monotonic(), self.config.health_ttl_s) or not worker.cache_ready:
                continue
            matched = 0
            for key in keys:
                if key not in worker.blocks:
                    break
                matched += 1
            best = max(best, matched)
        return best

    def warming(self, keys):
        if not self.config.prefix_wait_ms:
            return None, ()
        best = self.resident(keys)
        owner, prefix = None, ()
        for lease in self.pool.leases.values():
            if not self.owner_valid(lease):
                continue
            shared = 0
            for left, right in zip(keys, lease.prefix):
                if left != right:
                    break
                shared += 1
            if shared > best and shared * self.config.block_tokens >= self.config.prefix_wait_min_tokens:
                best, owner, prefix = shared, lease, keys[:shared]
        return owner, prefix

    def owner_valid(self, owner):
        worker = owner.prefill
        return (worker is not None and not owner.released and owner.epoch == worker.epoch and owner.engine_id == worker.engine_id
                and worker.available(monotonic(), self.config.health_ttl_s))

    def held(self, item, now):
        if item.owner is None or item.prefix_result != "waiting":
            return False
        if self.resident(item.prefix) == len(item.prefix):
            item.prefix_result = "cache_observed"
        elif not self.owner_valid(item.owner):
            item.prefix_result = "owner_lost"
        elif now >= item.prefix_deadline:
            item.prefix_result = "budget_expired"
        else:
            return True
        return False

    def first_runnable(self, now):
        # Only an intentional prefix hold may be bypassed. Once that short
        # budget ends, original FIFO position wins over every newer arrival.
        return next((item for item in self.pending
                     if now < item.deadline and not self.held(item, now)), None)

    async def acquire(self, request_id, tokens, deadline, trace):
        now = monotonic()
        if now >= deadline:
            raise TimeoutError("request deadline exceeded before scheduling")
        keys = tuple(prefix_keys(tokens, self.config.block_tokens, self.config.hash_seed))
        owner, prefix = self.warming(keys)
        if not self.pending and owner is None:
            try:
                trace.mark("routing_start")
                return self.pool.reserve(request_id, tokens)
            except Overloaded:
                trace.marks.pop("routing_start", None)
        if len(self.pending) >= self.config.max_pending:
            raise Overloaded("gateway pending queue is full")
        item = Pending(now, min(deadline, now + self.config.max_queue_wait_ms / 1000), owner, prefix,
                       now + self.config.prefix_wait_ms / 1000,
                       "waiting" if owner else "not_waited")
        self.pending.append(item)
        trace.mark("queue_start")
        self.pool.notify()
        try:
            while True:
                event = self.pool.changed
                now = monotonic()
                if not self.pool.ready():
                    raise Unavailable("the worker pool is unavailable")
                if now >= deadline:
                    raise TimeoutError("request deadline exceeded while queued")
                if now >= item.deadline:
                    raise Overloaded("gateway queue wait budget exceeded")
                if self.first_runnable(now) is item:
                    try:
                        trace.mark("routing_start")
                        lease = self.pool.reserve(request_id, tokens)
                    except Overloaded:
                        trace.marks.pop("routing_start", None)
                    else:
                        lease.decision["queue_wait_ms"] = round((monotonic() - item.entered) * 1000, 3)
                        lease.decision["prefix_wait"] = item.prefix_result
                        return lease
                # Events wake us on release, poll or drain. Timers also enforce
                # prefix budgets, FIFO progress and health expiry without polling.
                wake = min(other.deadline for other in self.pending if other.deadline > now)
                for other in self.pending:
                    if other.prefix_result == "waiting" and other.prefix_deadline > now:
                        wake = min(wake, other.prefix_deadline)
                for worker in self.pool.prefills + self.pool.decodes:
                    expiry = worker.healthy_at + self.config.health_ttl_s
                    if expiry > now:
                        wake = min(wake, expiry)
                try:
                    await asyncio.wait_for(event.wait(), max(0, wake - monotonic()))
                except asyncio.TimeoutError:
                    pass
        finally:
            trace.mark("queue_end")
            self.pending.remove(item)
            self.pool.notify()

    def snapshot(self):
        now = monotonic()
        return {"accepted": self.pool.active,
                "handoffs": sum(lease.prefill is not None for lease in self.pool.leases.values()),
                "local_executions": sum(lease.prefill is None for lease in self.pool.leases.values()),
                "pending": len(self.pending), "max_inflight": self.config.max_inflight,
                "max_pending": self.config.max_pending,
                "prefix_waiting": sum(item.prefix_result == "waiting" and now < item.prefix_deadline
                                      and self.owner_valid(item.owner)
                                      and self.resident(item.prefix) < len(item.prefix) for item in self.pending),
                "oldest_wait_ms": round(max((now - item.entered for item in self.pending), default=0) * 1000, 3)}
