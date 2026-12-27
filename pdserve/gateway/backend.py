"""vLLM observations and Mooncake request handoff."""

import asyncio
from contextlib import suppress
import math
from time import monotonic

import httpx

from ..mooncake_smoke import METRIC_SAMPLE
from ..placement import PlacementRouter
from ..vllm_kv import ReplayClient, VllmKvFeed


class BackendError(Exception):
    pass


class Backend:
    def __init__(self, config, client):
        self.config = config
        self.client = client

    async def get(self, url):
        response = await self.client.get(url, timeout=self.config.poll_timeout_s)
        response.raise_for_status()
        return response

    async def poll(self, worker, prefill):
        cfg = self.config
        try:
            await self.get(worker.config.url + "/health")
            version = (await self.get(worker.config.url + "/version")).json()["version"]
            if version.split("+", 1)[0] != cfg.vllm_release:
                raise ValueError("worker version differs from configured vllm_release")
            models = (await self.get(worker.config.url + "/v1/models")).json()["data"]
            if cfg.model not in {model["id"] for model in models}:
                raise ValueError("worker does not serve the configured model")
            text = (await self.get(worker.config.url + "/metrics")).text
            values = {}
            for line in text.splitlines():
                match = METRIC_SAMPLE.fullmatch(line)
                if match and match[1] in ("vllm:num_requests_running", "vllm:num_requests_waiting"):
                    value = float(match[2])
                    if not math.isfinite(value) or value < 0 or value != int(value):
                        raise ValueError("invalid worker queue gauge")
                    values[match[1]] = values.get(match[1], 0) + int(value)
            if len(values) != 2:
                raise ValueError("worker queue gauges missing")
            if prefill:
                info = (await self.get(worker.config.bootstrap + "/query")).json()
                if (set(info) != {"0"} or not isinstance(info["0"]["engine_id"], str)
                        or not info["0"]["engine_id"]):
                    raise ValueError("gateway requires a single data-parallel rank")
                engine = info["0"]["engine_id"]
                if engine != worker.engine_id:
                    worker.epoch += 1
                    worker.blocks = set()
                    worker.cache_ready = False
                    worker.feed = None
                worker.engine_id = engine
            worker.observed_requests = sum(values.values())
            worker.observed_running = values["vllm:num_requests_running"]
            worker.observed_waiting = values["vllm:num_requests_waiting"]
            worker.healthy_at = monotonic()
            worker.healthy = True
            worker.error = None
        except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError) as exc:
            worker.healthy = False
            worker.cache_ready = False
            worker.blocks = set()
            worker.error = type(exc).__name__
            return
        if prefill and worker.config.kv_replay:
            await self.poll_cache(worker)

    async def poll_cache(self, worker):
        cfg = self.config
        name = worker.config.id
        if worker.feed is None:
            worker.feed = VllmKvFeed(
                PlacementRouter(10_000_000),
                ReplayClient(worker.config.kv_replay, cfg.topic, cfg.poll_timeout_s),
                worker_id=name, namespace=cfg.model, block_tokens=cfg.block_tokens, epoch=worker.epoch,
            )
        feed = worker.feed
        try:
            await asyncio.to_thread(feed.sync, at_us=int(monotonic() * 1_000_000), queue_us=0)
            worker.blocks = feed.cached
            worker.cache_ready = True
        except (OSError, ValueError, RuntimeError) as exc:
            worker.blocks = set()
            worker.cache_ready = False
            worker.error = type(exc).__name__
            worker.feed = None

    async def tokenize(self, worker, prompt):
        return await self._tokenize(worker, {"model": self.config.model, "prompt": prompt,
                                             "add_special_tokens": True})

    async def tokenize_chat(self, worker, messages):
        # The worker owns its template and tokenizer. Render once, then send
        # these exact token IDs through the existing completion handoff.
        return await self._tokenize(worker, {"model": self.config.model, "messages": messages,
                                             "add_special_tokens": False,
                                             "add_generation_prompt": True,
                                             "continue_final_message": False})

    async def _tokenize(self, worker, payload):
        response = await self.client.post(worker.config.url + "/tokenize", json=payload)
        if response.status_code in (400, 422):
            raise ValueError("worker rejected prompt or chat template input")
        response.raise_for_status()
        try:
            tokens = response.json()["tokens"]
        except (ValueError, KeyError, TypeError) as exc:
            raise BackendError("worker returned invalid tokenization JSON") from exc
        if not isinstance(tokens, list) or not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise BackendError("worker returned invalid token IDs")
        return tokens

    async def prefill(self, lease, body, request_id):
        payload = dict(body, stream=False, max_tokens=1, kv_transfer_params={
            "do_remote_decode": True, "do_remote_prefill": False, "transfer_id": "xfer-" + request_id,
        })
        payload.pop("stream_options", None)
        response = await self.client.post(lease.prefill.config.url + "/v1/completions", json=payload,
                                          headers={"X-Request-Id": request_id, "X-data-parallel-rank": "0"})
        response.raise_for_status()

    async def decode(self, lease, body, request_id):
        payload = dict(body)
        if lease.prefill is not None:
            payload["kv_transfer_params"] = {
                "do_remote_decode": False, "do_remote_prefill": True, "transfer_id": "xfer-" + request_id,
                "remote_bootstrap_addr": lease.prefill.config.bootstrap, "remote_engine_id": lease.engine_id,
            }
        request = self.client.build_request("POST", lease.decode.config.url + "/v1/completions",
                                            json=payload, headers={"X-Request-Id": request_id})
        response = await self.client.send(request, stream=True)
        if response.status_code != 200:
            await response.aclose()
            raise BackendError(f"decoder returned HTTP {response.status_code}")
        return response


class Handoff:
    """Own both backend requests until completion, failure or disconnect."""

    def __init__(self, backend, lease, body, request_id, deadline, trace):
        self.backend = backend
        self.lease = lease
        self.body = body
        self.request_id = request_id
        self.deadline = deadline
        self.trace = trace
        self.prefill_task = None
        self.decode_task = None
        self.response = None
        self.next_task = None

    async def wait(self, task):
        watchers = {task}
        if self.prefill_task is not None and not self.prefill_task.done():
            watchers.add(self.prefill_task)
        while True:
            if self.prefill_task is not None and self.prefill_task.done():
                self.prefill_task.result()
            remaining = self.deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError("request deadline exceeded")
            done, _ = await asyncio.wait(watchers, timeout=remaining, return_when=asyncio.FIRST_COMPLETED)
            if not done:
                raise TimeoutError("request deadline exceeded")
            if task in done:
                return task.result()
            self.prefill_task.result()
            watchers.discard(self.prefill_task)

    async def run_prefill(self):
        self.trace.mark("prefill_dispatch")
        await self.backend.prefill(self.lease, self.body, self.request_id)
        self.trace.mark("prefill_response")
        self.lease.finish_prefill()

    async def run_decode(self):
        self.trace.mark("decode_dispatch")
        response = await self.backend.decode(self.lease, self.body, self.request_id)
        self.trace.mark("decode_headers")
        return response

    async def start(self):
        if self.lease.prefill is not None:
            self.prefill_task = asyncio.create_task(self.run_prefill())
        self.decode_task = asyncio.create_task(self.run_decode())
        self.response = await self.wait(self.decode_task)
        self.iterator = self.response.aiter_bytes()
        return await self.next()

    async def next(self):
        self.next_task = asyncio.create_task(self.iterator.__anext__())
        try:
            chunk = await self.wait(self.next_task)
        except StopAsyncIteration:
            self.trace.mark("decode_eof")
            raise
        self.trace.mark("decode_first_byte")
        return chunk

    async def finish(self):
        if self.prefill_task is not None:
            await asyncio.wait_for(asyncio.shield(self.prefill_task), max(0, self.deadline - monotonic()))

    async def close(self):
        for task in (self.next_task, self.decode_task, self.prefill_task):
            if task is not None:
                if not task.done():
                    task.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await task
        # A decoder can have returned while the prefiller failed in the same loop tick.
        if self.response is None and self.decode_task and not self.decode_task.cancelled():
            with suppress(Exception):
                self.response = self.decode_task.result()
        if self.response is not None:
            await self.response.aclose()
