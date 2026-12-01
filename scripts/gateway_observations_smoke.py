"""Real loopback HTTP against synthetic workers; no model/GPU performance claim."""

import argparse
import asyncio
import json
import logging
import os
from pathlib import Path
import socket
import subprocess
import sys
import threading
import time

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response, StreamingResponse

from pdserve.gateway.app import create_app
from pdserve.gateway.config import GatewayConfig


class TerminalLog(logging.FileHandler):
    def __init__(self, path):
        super().__init__(path, encoding="utf-8")
        self.terminals = 0
        self.ready = threading.Event()

    def emit(self, record):
        super().emit(record)
        if json.loads(record.getMessage()).get("event") == "request_end":
            self.terminals += 1
            if self.terminals == 5:
                self.ready.set()


def worker(prefill):
    app = FastAPI()

    @app.get("/health")
    async def health():
        return {"ok": True}

    @app.get("/version")
    async def version():
        return {"version": "0.27.1"}

    @app.get("/v1/models")
    async def models():
        return {"data": [{"id": "fixture"}]}

    @app.get("/query")
    async def query():
        return {"0": {"engine_id": "fixture-engine"}}

    @app.get("/metrics")
    async def metrics():
        return Response("vllm:num_requests_running 0\nvllm:num_requests_waiting 0\n")

    @app.post("/tokenize")
    async def tokenize():
        return {"tokens": [1] * 65}

    @app.post("/v1/completions")
    async def completion(request: Request):
        body = await request.json()
        if prefill:
            await asyncio.sleep(0.01)
            return {"choices": [{"text": "prefill"}]}
        if not body["stream"]:
            return {"choices": [{"text": "socket smoke"}], "usage": {"completion_tokens": 2}}

        async def stream():
            yield b": keepalive\r\n\r\n"
            await asyncio.sleep(0.02)
            yield b'data: {"choices":[{"text":""}]}\r\n\r\n'
            await asyncio.sleep(0.02)
            yield b'data: {"choices":[{"text":"socket smoke"}]}\r\n\r\n'
            if body["prompt"][0] == 999:
                while True:
                    await asyncio.sleep(0.05)
                    yield b": heartbeat\r\n\r\n"
            yield b'data: {"choices":[],"usage":{"completion_tokens":2}}\r\n\r\n'
            yield b"data: [DONE]\r\n\r\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, required=True,
                        help="new directory for the log, metrics and report")
    output = parser.parse_args().out_dir.resolve()
    output.mkdir(parents=True, exist_ok=False)
    logger = logging.getLogger("pdserve.requests")
    logger.setLevel(logging.INFO)
    handler = TerminalLog(output / "gateway.log")
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
    servers = []

    def launch(app):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(128)
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(
            app, log_config=None, access_log=False, timeout_graceful_shutdown=3))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        servers.append((server, thread, sock))
        thread.start()
        deadline = time.monotonic() + 10
        while not server.started:
            if not thread.is_alive() or time.monotonic() > deadline:
                raise RuntimeError("server did not start")
            time.sleep(0.02)
        return f"http://127.0.0.1:{port}"

    try:
        p0 = launch(worker(True))
        p1 = launch(worker(True))
        decoder = launch(worker(False))
        os.environ["OBS_TEST_KEY"] = "fixture-client"
        config = GatewayConfig.model_validate({
            "model": "fixture", "api_key_env": "OBS_TEST_KEY", "request_timeout_s": 2.0,
            "poll_interval_s": 0.1, "health_ttl_s": 2.0,
            "prefills": [{"id": "p0", "url": p0, "bootstrap": p0},
                         {"id": "p1", "url": p1, "bootstrap": p1}],
            "decodes": [{"id": "d0", "url": decoder}],
        })
        gateway = create_app(config)
        url = launch(gateway)
        with httpx.Client(base_url=url, headers={"Authorization": "Bearer fixture-client"},
                          timeout=5, trust_env=False) as client:
            deadline = time.monotonic() + 5
            while client.get("/readyz").status_code != 200:
                if time.monotonic() > deadline:
                    raise RuntimeError("gateway not ready")
                time.sleep(0.02)
            body = {"model": "fixture", "prompt": "test", "stream": True, "max_tokens": 2}
            response = client.post("/v1/completions", json=body)
            assert response.status_code == 200
            assert response.content.endswith(b"data: [DONE]\n\n")
            response = client.post("/v1/completions", json=dict(body, stream=False))
            assert response.status_code == 200
            assert response.json()["usage"]["completion_tokens"] == 2
            with client.stream("POST", "/v1/completions",
                               json=dict(body, prompt=[999] * 65)) as response:
                for line in response.iter_lines():
                    if "socket smoke" in line:
                        break
            assert client.post("/v1/completions", json=dict(body, prompt=[])).status_code == 400
            assert client.post("/v1/completions", json=body,
                               headers={"Authorization": "bad"}).status_code == 401
            assert handler.ready.wait(3), "terminal observations did not finish"
            assert gateway.state.pool.active == 0
            workers = gateway.state.pool.prefills + gateway.state.pool.decodes
            assert all(w.inflight == 0 and w.reserved_us == 0 for w in workers)
            metrics = client.get("/metrics").text
            assert 'pdserve_stream_first_content_seconds_count{outcome="success"} 1.0' in metrics
            (output / "metrics.txt").write_text(metrics, encoding="utf-8")
        handler.flush()
        subprocess.run([sys.executable, "-m", "pdserve", "gateway-report", str(output / "gateway.log"),
                        "--output", str(output / "report.json")], check=True)
        report = json.loads((output / "report.json").read_text(encoding="utf-8"))
        assert report["requests"] == 5, report
        assert report["outcomes"] == {"400": 1, "401": 1, "cancelled": 1, "success": 2}, report
        assert report["gateway_first_content"]["samples"] == 1, report
        print(json.dumps({"scope": __doc__, "artifact_dir": str(output), "requests": report["requests"],
                          "outcomes": report["outcomes"]}))
    finally:
        for server, thread, sock in reversed(servers):
            server.should_exit = True
            thread.join(5)
            sock.close()
        logger.removeHandler(handler)
        handler.close()


if __name__ == "__main__":
    main()
