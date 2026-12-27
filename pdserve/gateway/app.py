"""ASGI application with bounded admission and request-scoped backend ownership."""

import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
import os
import secrets
from time import monotonic
from uuid import uuid4

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from prometheus_client import CollectorRegistry, Counter, Gauge, generate_latest
from pydantic import ValidationError
from starlette.requests import ClientDisconnect

from .backend import Backend, BackendError, Handoff
from .chat import ChatResponse
from .config import ChatCompletion, Completion
from .pool import Overloaded, Pool, Unavailable
from .observations import RequestMetrics, RequestTrace
from .scheduler import Scheduler
from .registry import TopologyError, WorkerRegistry
from .sse import CompletionSSE, StreamProtocolError


LOG = logging.getLogger("pdserve.requests")


def error(status, message, request_id):
    return JSONResponse({"error": {"message": message, "type": "gateway_error", "code": status}},
                        status_code=status, headers={"X-Request-Id": request_id})


class OwnedResponse(StreamingResponse):
    def __init__(self, iterator, close, deadline, completed, failed, **kwargs):
        super().__init__(iterator, **kwargs)
        self.close = close
        self.deadline = deadline
        self.completed = completed
        self.failed = failed

    async def __call__(self, scope, receive, send):
        try:
            # Include downstream socket backpressure. Allow a bounded 100 ms to
            # flush a terminal SSE error after the backend deadline has fired.
            await asyncio.wait_for(super().__call__(scope, receive, send),
                                   max(0, self.deadline - monotonic()) + 0.1)
            self.completed()
        except (TimeoutError, asyncio.TimeoutError):
            self.failed("stream_timeout")
            raise
        except (asyncio.CancelledError, ClientDisconnect):
            self.failed("cancelled")
            raise
        except BaseException:
            self.failed("response_error")
            raise
        finally:
            task = asyncio.create_task(self.close())
            await asyncio.shield(task)


def create_app(config, *, transport=None):
    pool = Pool(config)
    scheduler = Scheduler(pool)
    registry = CollectorRegistry()
    observations = RequestMetrics(registry, LOG)
    routes = Counter("pdserve_routes_total", "Admitted worker pairs", ["prefill", "decode"], registry=registry)
    local_routes = Counter("pdserve_local_routes_total", "Locally executed requests", ["decode"], registry=registry)
    active = Gauge("pdserve_inflight", "Requests admitted by this gateway", registry=registry)
    pending = Gauge("pdserve_pending", "Tokenized requests waiting without a worker lease", registry=registry)
    handoffs = Gauge("pdserve_handoffs", "Owned P/D handoffs", registry=registry)
    health = Gauge("pdserve_worker_ready", "Fresh serving health by worker", ["worker"], registry=registry)
    cache = Gauge("pdserve_worker_cache_ready", "Usable KV inventory by worker", ["worker"], registry=registry)
    work = Gauge("pdserve_prefill_reserved_seconds", "Pending estimated prefill work, excluding completed prefill",
                 ["worker"], registry=registry)
    profile_work = Gauge("pdserve_prefill_profile_reserved_seconds", "Pending work estimated by the cost profile",
                         ["worker"], registry=registry)
    local_work = Gauge("pdserve_local_reserved_seconds", "Local decode-worker prefill work held until termination",
                       ["worker"], registry=registry)
    api_key = os.environ[config.api_key_env] if config.api_key_env else None
    backend_key = os.environ[config.backend_api_key_env] if config.backend_api_key_env else None
    admin_key = os.environ[config.admin_api_key_env] if config.admin_api_key_env else None
    if api_key == "" or backend_key == "" or admin_key == "":
        raise ValueError("configured API key environment variable is empty")

    @asynccontextmanager
    async def lifespan(app):
        headers = {"Authorization": f"Bearer {backend_key}"} if backend_key else {}
        async with httpx.AsyncClient(headers=headers, transport=transport, timeout=config.request_timeout_s,
                                     limits=httpx.Limits(max_connections=config.max_inflight * 3 + 32),
                                     trust_env=False) as client:
            app.state.backend = Backend(config, client)
            workers = WorkerRegistry(pool, app.state.backend)
            app.state.workers = workers
            workers.start()
            try:
                yield
            finally:
                pool.closing = True
                pool.notify()
                await workers.stop()

    app = FastAPI(title="PD Serve Lab", version="0.1.0", lifespan=lifespan)
    app.state.pool = pool
    app.state.scheduler = scheduler
    app.state.registry = registry

    @app.get("/healthz")
    async def healthz():
        return {"status": "alive"}

    @app.get("/readyz")
    async def readyz():
        return JSONResponse({"ready": pool.ready()}, status_code=200 if pool.ready() else 503)

    @app.get("/metrics")
    async def metrics():
        pending.set(len(scheduler.pending))
        handoffs.set(sum(lease.prefill is not None for lease in pool.leases.values()))
        for gauge in (health, cache, work, profile_work, local_work):
            gauge.clear()
        for worker in pool.prefills + pool.decodes:
            available = worker.available(monotonic(), config.health_ttl_s)
            health.labels(worker.config.id).set(available)
            cache.labels(worker.config.id).set(available and worker.cache_ready)
        for worker in pool.prefills:
            work.labels(worker.config.id).set(worker.reserved_us / 1_000_000)
            profile_work.labels(worker.config.id).set(worker.profile_reserved_us / 1_000_000)
        for worker in pool.decodes:
            local_work.labels(worker.config.id).set(worker.local_reserved_us / 1_000_000)
        return Response(generate_latest(registry), media_type="text/plain; version=0.0.4")

    def authorized(request):
        return api_key is None or secrets.compare_digest(request.headers.get("authorization", ""), "Bearer " + api_key)

    def admin_authorized(request):
        return admin_key is not None and secrets.compare_digest(
            request.headers.get("authorization", ""), "Bearer " + admin_key)

    @app.get("/admin/scheduler")
    async def scheduling(request: Request):
        if not admin_authorized(request):
            return error(401 if admin_key else 404, "admin API unavailable or unauthorized", uuid4().hex)
        return scheduler.snapshot()

    @app.get("/admin/workers")
    async def workers(request: Request):
        if not admin_authorized(request):
            return error(401 if admin_key else 404, "admin API unavailable or unauthorized", uuid4().hex)
        return {"revision": app.state.workers.revision,
                "retired": [{"id": w.config.id, "generation": w.generation,
                             "inflight": w.inflight, "tokenizing": w.tokenizing} for w in pool.retired.values()],
                "workers": [{"id": w.config.id, "generation": w.generation, "tokenizing": w.tokenizing,
                             "role": "prefill" if w in pool.prefills else "decode",
                             "ready": w.available(monotonic(), config.health_ttl_s),
                             "draining": w.draining, "inflight": w.inflight,
                             "observed_requests": w.observed_requests, "cache_ready": w.cache_ready,
                             "observed_running": w.observed_running, "observed_waiting": w.observed_waiting,
                             "reserved_prefill_us": w.reserved_us,
                             "profile_reserved_prefill_us": w.profile_reserved_us,
                             "unprofiled_pending": w.unprofiled_pending, "local_reserved_us": w.local_reserved_us,
                             "cached_blocks": len(w.blocks), "epoch": w.epoch, "last_error": w.error}
                            for w in pool.prefills + pool.decodes]}

    @app.post("/admin/topology/reconcile")
    async def reconcile(request: Request):
        if not admin_authorized(request):
            return error(401 if admin_key else 404, "admin API unavailable or unauthorized", uuid4().hex)
        try:
            return await app.state.workers.reconcile()
        except TopologyError as exc:
            return error(exc.status, str(exc), uuid4().hex)

    @app.post("/admin/workers/{worker_id}/{action}")
    async def drain(worker_id: str, action: str, request: Request):
        if not admin_authorized(request):
            return error(401 if admin_key else 404, "admin API unavailable or unauthorized", uuid4().hex)
        worker = next((w for w in pool.prefills + pool.decodes if w.config.id == worker_id), None)
        if worker is None or action not in ("drain", "resume"):
            return error(404, "unknown worker or action", uuid4().hex)
        expected = request.query_params.get("generation")
        if expected is not None and expected != worker.generation:
            return error(409, "worker generation changed", uuid4().hex)
        worker.draining = action == "drain"
        pool.notify()
        return {"id": worker_id, "generation": worker.generation, "draining": worker.draining,
                "inflight": worker.inflight, "tokenizing": worker.tokenizing}

    @app.get("/v1/models")
    async def models(request: Request):
        if not authorized(request):
            return error(401, "invalid API key", uuid4().hex)
        return {"object": "list", "data": [{"id": config.model, "object": "model", "owned_by": "pdserve"}]}

    @app.post("/v1/chat/completions")
    @app.post("/v1/completions")
    async def completions(request: Request):
        request_id = uuid4().hex
        start = monotonic()
        trace = RequestTrace(request_id, config.model, config.policy, start=start)
        chat = request.url.path == "/v1/chat/completions"
        trace.api = "chat.completions" if chat else "completions"
        deadline = start + config.request_timeout_s
        if not authorized(request):
            observations.finish(trace, "401")
            return error(401, "invalid API key", request_id)
        try:
            pool.enter()
        except (Unavailable, Overloaded) as exc:
            status = 503 if isinstance(exc, Unavailable) else 429
            observations.finish(trace, str(status))
            return error(status, str(exc), request_id)
        active.inc()
        trace.mark("admitted")
        handoff = None
        lease = None
        released = False
        outcome = "cancelled"
        body_read = asyncio.Event()
        chat_response = None

        async def close():
            nonlocal released
            if released:
                return
            released = True
            try:
                if handoff is not None:
                    await handoff.close()
            finally:
                if lease is not None:
                    lease.release()
                pool.leave()
                active.dec()
                observations.finish(trace, outcome)

        async def prepare():
            nonlocal handoff, lease, chat_response
            raw = bytearray()
            async for chunk in request.stream():
                raw.extend(chunk)
                if len(raw) > config.max_body_bytes:
                    raise ValueError("request body exceeds max_body_bytes")
            body_read.set()
            body = (ChatCompletion if chat else Completion).model_validate_json(raw)
            trace.stream = body.stream
            output_tokens = body.output_tokens if chat else body.max_tokens
            if body.model != config.model or output_tokens > config.max_output_tokens:
                raise ValueError("model or output token limit differs from gateway configuration")
            if chat and config.vllm_release != "0.27.1":
                raise Unavailable("chat rendering is supported with vLLM 0.27.1")
            if chat or isinstance(body.prompt, str):
                trace.mark("tokenization_start")
                candidates = [w for w in pool.prefills if w.available(monotonic(), config.health_ttl_s)]
                if not candidates:
                    raise Unavailable("no tokenizer worker is available")
                tokenizer = candidates[0]
                tokenizer.tokenizing += 1
                try:
                    if chat:
                        tokens = await app.state.backend.tokenize_chat(
                            tokenizer, [m.model_dump(exclude_none=True) for m in body.messages])
                    else:
                        tokens = await app.state.backend.tokenize(tokenizer, body.prompt)
                finally:
                    tokenizer.tokenizing -= 1
                    pool.notify()
            else:
                tokens = body.prompt
            if len(tokens) > config.max_prompt_tokens:
                raise ValueError("prompt exceeds max_prompt_tokens")
            trace.prompt_tokens = len(tokens)
            trace.mark("prompt_ready")
            lease = await scheduler.acquire(request_id, tokens, deadline, trace)
            trace.mark("routed")
            trace.execution = lease.decision["execution"]["mode"]
            trace.prefill = lease.prefill.config.id if lease.prefill else None
            trace.decode = lease.decode.config.id
            trace.prefill_epoch = lease.prefill.epoch if lease.prefill else None
            payload = body.completion_payload(tokens) if chat else body.model_dump(exclude_none=True)
            payload["prompt"] = tokens
            if chat:
                chat_response = ChatResponse(request_id, config.model,
                                             include_usage=bool(body.stream_options and body.stream_options.include_usage))
            handoff = Handoff(app.state.backend, lease, payload, request_id, deadline, trace)
            if lease.prefill:
                routes.labels(lease.prefill.config.id, lease.decode.config.id).inc()
            else:
                local_routes.labels(lease.decode.config.id).inc()
            LOG.info(json.dumps({"request_id": request_id, "event": "route",
                                 "decode": lease.decode.config.id, "decision": lease.decision,
                                 "prefill_generation": lease.prefill.generation if lease.prefill else None,
                                 "decode_generation": lease.decode.generation}))
            first = await handoff.start()
            if not body.stream:
                chunks = bytearray(first)
                if len(chunks) > 16 * 1024 * 1024:
                    raise BackendError("backend response exceeds size limit")
                while True:
                    try:
                        chunks.extend(await handoff.next())
                    except StopAsyncIteration:
                        break
                    if len(chunks) > 16 * 1024 * 1024:
                        raise BackendError("backend response exceeds size limit")
                await handoff.finish()
                try:
                    decoded = json.loads(chunks)
                    if (not isinstance(decoded, dict) or not isinstance(decoded.get("choices"), list)
                            or not decoded["choices"] or any(not isinstance(c, dict)
                                                            for c in decoded["choices"])):
                        raise ValueError("missing choices")
                except (ValueError, TypeError) as exc:
                    raise BackendError("invalid decoder JSON response") from exc
                trace.observe_completion(decoded)
                first = chat_response.buffered(decoded) if chat_response else bytes(chunks)
            return body.stream, first

        try:
            preparation = asyncio.create_task(prepare())
            try:
                while not preparation.done():
                    # is_disconnected consumes ASGI receive messages; never race the body reader.
                    if body_read.is_set() and await request.is_disconnected():
                        raise asyncio.CancelledError()
                    await asyncio.wait({preparation}, timeout=min(0.1, max(0, deadline - monotonic())))
                    if monotonic() >= deadline:
                        raise TimeoutError("request deadline exceeded")
                streaming, first = preparation.result()
            finally:
                if not preparation.done():
                    preparation.cancel()
                with suppress(asyncio.CancelledError, Exception):
                    await preparation
        except (asyncio.CancelledError, ClientDisconnect):
            await close()
            raise
        except (ValueError, ValidationError, Unavailable, Overloaded, httpx.HTTPError, BackendError,
                TimeoutError, asyncio.TimeoutError, StopAsyncIteration) as exc:
            if isinstance(exc, (ValueError, ValidationError)):
                status, message = 400, "invalid request parameters"
            elif isinstance(exc, (Unavailable, Overloaded)):
                status, message = (503 if isinstance(exc, Unavailable) else 429), str(exc)
            elif isinstance(exc, (TimeoutError, asyncio.TimeoutError, httpx.TimeoutException)):
                status, message = 504, "backend request timed out"
            else:
                status, message = 502, "backend request failed"
            outcome = str(status)
            await close()
            return error(status, message, request_id)
        except BaseException:
            await close()
            raise

        async def stream():
            nonlocal outcome
            frames = CompletionSSE()
            try:
                if not streaming:
                    yield first
                    outcome = "success"
                    return
                if chat_response:
                    yield chat_response.start()
                chunk = first
                while True:
                    for wire, payload, done in frames.feed(chunk):
                        if payload is not None:
                            trace.observe_completion(payload)
                        if not done:
                            yield chat_response.convert(payload) if chat_response and payload is not None else wire
                    try:
                        chunk = await handoff.next()
                    except StopAsyncIteration:
                        break
                await handoff.finish()
                for wire, payload, done in frames.finish():
                    if payload is not None:
                        trace.observe_completion(payload)
                    if not done:
                        yield chat_response.convert(payload) if chat_response and payload is not None else wire
                yield b"data: [DONE]\n\n"
                outcome = "success"
            except (httpx.HTTPError, BackendError, StreamProtocolError, TimeoutError, asyncio.TimeoutError):
                outcome = "stream_error"
                yield b'data: {"error":{"type":"gateway_error","message":"backend stream failed"}}\n\n'

        def completed():
            if outcome != "cancelled":
                trace.mark("response_complete")

        def failed(reason):
            nonlocal outcome
            outcome = reason

        route_headers = {"X-Request-Id": request_id, "X-PD-Decode": lease.decode.config.id,
                         "X-PD-Decode-Generation": lease.decode.generation,
                         "X-PD-Execution": lease.decision["execution"]["mode"]}
        if lease.prefill:
            route_headers.update({"X-PD-Prefill": lease.prefill.config.id,
                                  "X-PD-Prefill-Generation": lease.prefill.generation})
        return OwnedResponse(stream(), close, deadline, completed, failed,
                             media_type="text/event-stream" if streaming else "application/json",
                             headers=route_headers)

    return app
