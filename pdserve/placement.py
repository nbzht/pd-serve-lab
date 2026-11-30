"""Sequence-fenced worker inventories and explainable prefill placement."""

from dataclasses import dataclass
from threading import Lock

from .model import integer, jsonl_objects


TIERS = ("gpu", "host", "remote")
PLACEMENT_POLICIES = ("kv-aware", "load-only")
UPDATE_FIELDS = {"worker_id", "epoch", "seq", "at_us"}
SNAPSHOT_FIELDS = {"namespace", "block_tokens", "queue_us", "ready", "prefill_us_per_token",
                   "host_read_us_per_token", "remote_read_us_per_token", "blocks"}
DELTA_FIELDS = {"queue_us", "ready", "add", "remove"}
ROUTE_FIELDS = {"request_id", "namespace", "block_tokens", "prompt_tokens", "prefix", "at_us"}


def validate_shape(record, required, optional=()):
    if not isinstance(record, dict):
        raise ValueError("routing message must be an object")
    version = record.get("schema_version", 1)
    if type(version) is not int or version != 1:
        raise ValueError("routing message schema_version must be 1")
    missing = required - record.keys()
    unknown = record.keys() - required - set(optional) - {"type", "schema_version"}
    if missing or unknown:
        raise ValueError(f"invalid message fields: missing={sorted(missing)}, unknown={sorted(unknown)}")


def label(value, field):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def block_list(value, field):
    if not isinstance(value, list):
        raise ValueError(f"{field} must be a list of block IDs")
    return [label(block, field) for block in value]


def tier_blocks(value, field):
    if not isinstance(value, dict) or value.keys() - set(TIERS):
        raise ValueError(f"{field} must be an object keyed by gpu, host or remote")
    return {tier: set(block_list(value.get(tier, []), f"{field}.{tier}")) for tier in TIERS}


def ready_flag(value):
    if type(value) is not bool:
        raise ValueError("ready must be a boolean")
    return value


@dataclass
class Inventory:
    namespace: str
    block_tokens: int
    queue_us: int
    ready: bool
    load_at_us: int
    prefill_us_per_token: int
    read_cost: dict[str, int]
    blocks: dict[str, set[str]]

    @classmethod
    def from_snapshot(cls, record):
        for field in ("block_tokens", "prefill_us_per_token"):
            integer(record[field], field, 1)
        for field in ("queue_us", "host_read_us_per_token", "remote_read_us_per_token"):
            integer(record[field], field)
        return cls(
            namespace=label(record["namespace"], "namespace"), block_tokens=record["block_tokens"],
            queue_us=record["queue_us"], ready=ready_flag(record["ready"]), load_at_us=record["at_us"],
            prefill_us_per_token=record["prefill_us_per_token"],
            read_cost={"gpu": 0, "host": record["host_read_us_per_token"],
                       "remote": record["remote_read_us_per_token"]},
            blocks=tier_blocks(record["blocks"], "blocks"),
        )

    def estimate(self, prefix, prompt_tokens):
        cold_prefill_us = prompt_tokens * self.prefill_us_per_token
        best_cost = cold_prefill_us
        best_reused = dict.fromkeys(TIERS, 0)
        reused = dict.fromkeys(TIERS, 0)
        restore_us = 0
        for index, block in enumerate(prefix, 1):
            available = [tier for tier in TIERS if block in self.blocks[tier]]
            if not available:
                break
            tier = min(available, key=self.read_cost.__getitem__)
            reused[tier] += self.block_tokens
            restore_us += self.block_tokens * self.read_cost[tier]
            uncached = prompt_tokens - index * self.block_tokens
            cost = uncached * self.prefill_us_per_token + restore_us
            if cost <= best_cost:
                best_cost = cost
                best_reused = reused.copy()
        prefill_us = (prompt_tokens - sum(best_reused.values())) * self.prefill_us_per_token
        return {"predicted_us": self.queue_us + best_cost, "queue_us": self.queue_us,
                "prefill_us": prefill_us, "restore_us": best_cost - prefill_us,
                "cold_prefill_us": cold_prefill_us, "reused_tokens": best_reused}


@dataclass
class WorkerRevision:
    epoch: int
    sequence: int
    at_us: int
    inventory: Inventory | None

    @property
    def position(self):
        return self.epoch, self.sequence


class PlacementRouter:
    """Apply ordered worker state and rank prefill candidates under one lock."""

    def __init__(self, max_load_age_us, policy="kv-aware"):
        integer(max_load_age_us, "max_load_age_us", 1)
        if policy not in PLACEMENT_POLICIES:
            raise ValueError(f"invalid placement policy {policy!r}")
        self._policy = policy
        self._max_load_age_us = max_load_age_us
        self._workers: dict[str, WorkerRevision] = {}
        self._lock = Lock()

    def apply(self, record):
        if not isinstance(record, dict):
            raise ValueError("worker update must be an object")
        kind = record.get("type")
        if kind == "snapshot":
            validate_shape(record, UPDATE_FIELDS | SNAPSHOT_FIELDS)
            inventory = Inventory.from_snapshot(record)
        elif kind == "delta":
            validate_shape(record, UPDATE_FIELDS, DELTA_FIELDS)
            added = tier_blocks(record.get("add", {}), "add")
            removed = tier_blocks(record.get("remove", {}), "remove")
            for tier in TIERS:
                if added[tier] & removed[tier]:
                    raise ValueError(f"one delta cannot add and remove the same {tier} block")
            if "queue_us" in record:
                integer(record["queue_us"], "queue_us")
            if "ready" in record:
                ready_flag(record["ready"])
            inventory = None
        else:
            raise ValueError("worker update type must be snapshot or delta")

        worker_id = label(record["worker_id"], "worker_id")
        for field in ("epoch", "seq", "at_us"):
            integer(record[field], field)
        update = WorkerRevision(record["epoch"], record["seq"], record["at_us"], inventory)
        with self._lock:
            previous = self._workers.get(worker_id)
            if previous is not None:
                if update.position < previous.position:
                    return "stale"
                if update.position == previous.position and (kind == "delta" or previous.inventory is not None):
                    return "stale"
                if update.at_us < previous.at_us and update.epoch == previous.epoch:
                    raise ValueError(f"worker {worker_id!r} time went backwards in epoch {update.epoch}")
            if kind == "delta" and previous is not None and previous.inventory is not None:
                if update.epoch == previous.epoch and update.sequence == previous.sequence + 1:
                    state = previous.inventory
                    for tier in TIERS:
                        state.blocks[tier].difference_update(removed[tier])
                        state.blocks[tier].update(added[tier])
                    if "queue_us" in record:
                        state.queue_us = record["queue_us"]
                        state.load_at_us = update.at_us
                    if "ready" in record:
                        state.ready = record["ready"]
                    update.inventory = state
            self._workers[worker_id] = update
            return "applied" if update.inventory is not None else "needs_snapshot"

    def route(self, record, *, policy=None):
        policy = self._policy if policy is None else policy
        if policy not in PLACEMENT_POLICIES:
            raise ValueError(f"invalid placement policy {policy!r}")
        validate_shape(record, ROUTE_FIELDS)
        if record.get("type", "route") != "route":
            raise ValueError("request type must be route")
        request_id = label(record["request_id"], "request_id")
        namespace = label(record["namespace"], "namespace")
        for field in ("block_tokens", "prompt_tokens", "at_us"):
            integer(record[field], field, 0 if field == "at_us" else 1)
        prefix = block_list(record["prefix"], "prefix")
        size = record["block_tokens"]
        prompt = record["prompt_tokens"]
        if len(prefix) * size > prompt:
            raise ValueError("prefix contains more full blocks than prompt_tokens allows")
        if policy == "load-only":
            prefix = []

        candidates = []
        excluded = {}
        now = record["at_us"]
        with self._lock:
            for worker_id, worker in sorted(self._workers.items()):
                inventory = worker.inventory
                if inventory is None:
                    excluded[worker_id] = "needs_snapshot"
                elif inventory.namespace != namespace or inventory.block_tokens != size:
                    excluded[worker_id] = "incompatible_scope"
                elif not inventory.ready:
                    excluded[worker_id] = "not_ready"
                elif worker.at_us > now or now - inventory.load_at_us > self._max_load_age_us:
                    excluded[worker_id] = "stale_or_future_state"
                else:
                    candidates.append({"worker_id": worker_id, "epoch": worker.epoch, "seq": worker.sequence,
                                       **inventory.estimate(prefix, prompt)})
        candidates.sort(key=lambda result: (result["predicted_us"], result["worker_id"]))
        return {"schema_version": 1, "request_id": request_id, "policy": policy,
                "worker_id": candidates[0]["worker_id"] if candidates else None,
                "candidates": candidates, "excluded": excluded}


def replay_placement(text, source, max_load_age_us, policy="kv-aware"):
    router = PlacementRouter(max_load_age_us, policy)
    decisions = []
    for line, record in jsonl_objects(text, source):
        try:
            if record.get("type") == "route":
                decisions.append(router.route(record))
            else:
                router.apply(record)
        except ValueError as exc:
            raise ValueError(f"{source}:{line}: {exc}") from exc
    if not decisions:
        raise ValueError(f"{source}: expected at least one route request")
    return decisions
