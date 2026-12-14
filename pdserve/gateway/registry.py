"""Apply a trusted topology file while admitted requests retain their workers."""

import asyncio
from hashlib import sha256
from time import monotonic

from .config import WorkerTopology
from .pool import Worker


class TopologyError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


def revision(topology):
    return sha256(topology.model_dump_json().encode()).hexdigest()


class WorkerRegistry:
    def __init__(self, pool, backend):
        self.pool = pool
        self.backend = backend
        topology = WorkerTopology(prefills=pool.config.prefills, decodes=pool.config.decodes)
        self.revision = revision(topology)
        self.lock = asyncio.Lock()
        self.collectors = {}
        self.tasks = set()

    def observe(self, worker, prefill):
        async def collect():
            while True:
                await self.backend.poll(worker, prefill)
                self.pool.notify()
                await asyncio.sleep(self.pool.config.poll_interval_s)

        task = asyncio.create_task(collect())
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        self.collectors[worker] = task

    def start(self):
        for worker in self.pool.prefills:
            self.observe(worker, True)
        for worker in self.pool.decodes:
            self.observe(worker, False)

    async def stop(self):
        tasks = list(self.tasks)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    def read_desired(self):
        try:
            desired = WorkerTopology.read(self.pool.config.topology_file)
        except (OSError, ValueError) as exc:
            raise TopologyError(422, "cannot load a valid worker topology file") from exc
        return desired

    async def reconcile(self):
        if not self.pool.config.topology_file:
            raise TopologyError(409, "configure topology_file to enable online worker changes")
        if self.lock.locked():
            raise TopologyError(409, "a worker topology update is in progress")
        async with self.lock:
            desired = await asyncio.to_thread(self.read_desired)
            target = revision(desired)
            if target == self.revision:
                return {"revision": target, "activated": [], "withdrawn": []}
            pool = self.pool
            candidates = {}
            next_pools = []
            for prefill, current, specs in ((True, pool.prefills, desired.prefills),
                                           (False, pool.decodes, desired.decodes)):
                current_by_id = {w.config.id: w for w in current}
                workers = []
                for spec in specs:
                    worker = current_by_id.get(spec.id)
                    if worker is None or worker.config != spec:
                        worker = Worker(spec)
                        candidates[worker] = prefill
                    workers.append(worker)
                next_pools.append(workers)

            # Never publish a partial update. Existing collectors and requests
            # keep running throughout the candidate compatibility checks.
            probes = [asyncio.create_task(self.backend.poll(w, p)) for w, p in candidates.items()]
            try:
                await asyncio.wait_for(asyncio.gather(*probes), pool.config.poll_timeout_s * 8)
            except (asyncio.TimeoutError, ValueError, RuntimeError, OSError) as exc:
                raise TopologyError(503, "candidate compatibility check failed") from exc
            finally:
                for probe in probes:
                    probe.cancel()
                await asyncio.gather(*probes, return_exceptions=True)

            if pool.closing:
                raise TopologyError(503, "gateway is shutting down")
            latest = await asyncio.to_thread(self.read_desired)
            if revision(latest) != target:
                raise TopologyError(409, "desired topology changed during validation")
            if pool.closing:
                raise TopologyError(503, "gateway is shutting down")
            for worker in candidates:
                if not worker.available(monotonic(), pool.config.health_ttl_s):
                    raise TopologyError(503, f"candidate {worker.config.id} failed its compatibility check")
            next_prefills, next_decodes = next_pools
            retained = set(next_prefills + next_decodes)
            withdrawn = [w for w in pool.prefills + pool.decodes if w not in retained]
            owned = [w for w in [*withdrawn, *pool.retired.values()] if w.owned]
            for worker in candidates:
                addresses = worker.config.endpoints()
                if any(addresses & old.config.endpoints()
                       or (worker.engine_id and worker.engine_id == old.engine_id) for old in owned):
                    raise TopologyError(409, "drain the old generation before reusing its endpoints or engine")

            # No await between the last ownership check and the generation swap.
            pool.prefills, pool.decodes = next_prefills, next_decodes
            for worker in withdrawn:
                worker.draining = True
                self.collectors.pop(worker).cancel()
                if worker.owned:
                    pool.retired[worker.generation] = worker
            for worker, prefill in candidates.items():
                self.observe(worker, prefill)
            self.revision = target
            pool.notify()
            return {"revision": target,
                    "activated": [dict(id=w.config.id, generation=w.generation) for w in candidates],
                    "withdrawn": [dict(id=w.config.id, generation=w.generation) for w in withdrawn]}
