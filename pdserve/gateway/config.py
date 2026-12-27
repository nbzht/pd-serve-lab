"""Strict configuration and supported request contracts."""

import json
import math
from pathlib import Path
from typing import Annotated, Literal
from urllib.parse import urlsplit

import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


PositiveInt = Annotated[int, Field(strict=True, gt=0)]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class WorkerConfig(StrictModel):
    id: str = Field(pattern=r"^[A-Za-z0-9_-]{1,64}$")
    url: str
    max_inflight: PositiveInt = 16
    bootstrap: str | None = None
    kv_replay: str | None = None
    supports_local_prefill: bool = False

    @field_validator("url", "bootstrap")
    @classmethod
    def http_url(cls, value):
        if value is None:
            return value
        parsed = urlsplit(value)
        if (parsed.scheme not in ("http", "https") or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/")):
            raise ValueError("expected an HTTP origin without credentials, query or path")
        return value.rstrip("/")

    def endpoints(self):
        addresses = {str(httpx.URL(self.url))}
        if self.bootstrap:
            addresses.add(str(httpx.URL(self.bootstrap)))
        if self.kv_replay:
            addresses.add(self.kv_replay)
        return addresses


class WorkerTopology(StrictModel):
    prefills: list[WorkerConfig]
    decodes: list[WorkerConfig]

    @model_validator(mode="after")
    def worker_contract(self):
        workers = self.prefills + self.decodes
        if len({w.id for w in workers}) != len(workers) or len({w.url for w in workers}) != len(workers):
            raise ValueError("worker IDs and HTTP origins must be unique")
        if any(w.bootstrap is None for w in self.prefills):
            raise ValueError("each prefiller requires a Mooncake bootstrap origin")
        if any(w.supports_local_prefill for w in self.prefills):
            raise ValueError("supports_local_prefill is only valid for decoders")
        return self

    @classmethod
    def read(cls, path):
        with Path(path).open("rb") as source:
            raw = source.read(1048577)
        if len(raw) > 1048576:
            raise ValueError("worker topology exceeds 1 MiB")
        topology = cls.model_validate(json.loads(raw))
        claimed = set()
        for worker in topology.prefills + topology.decodes:
            try:
                addresses = worker.endpoints()
            except httpx.InvalidURL as exc:
                raise ValueError(f"invalid endpoint for worker {worker.id}") from exc
            if addresses & claimed:
                raise ValueError(f"worker {worker.id} shares an endpoint with another worker")
            claimed.update(addresses)
        return topology


class GatewayConfig(WorkerTopology):
    schema_version: Literal[1] = 1
    model: str = Field(min_length=1)
    vllm_release: Literal["0.27.1", "0.34.0"] = "0.27.1"
    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    policy: Literal["kv-aware", "load-only"] = "kv-aware"
    block_tokens: PositiveInt = 16
    hash_seed: str = "0"
    topic: str = "pd-kv"
    max_inflight: PositiveInt = 64
    max_pending: int = Field(default=0, ge=0)
    max_queue_wait_ms: int = Field(default=0, ge=0)
    max_decode_waiting: PositiveInt | None = None
    direct_decode_min_savings_ms: int | None = Field(default=None, ge=0)
    prefix_wait_ms: int = Field(default=0, ge=0)
    prefix_wait_min_tokens: PositiveInt = 256
    max_body_bytes: PositiveInt = 1_048_576
    max_prompt_tokens: PositiveInt = 32768
    max_output_tokens: PositiveInt = 4096
    request_timeout_s: float = 120.0
    poll_interval_s: float = 1.0
    poll_timeout_s: float = 2.0
    health_ttl_s: float = 5.0
    prefill_us_per_token: PositiveInt = 10
    queue_us_per_request: PositiveInt = 1000
    cost_profile: str | None = None
    cost_profile_max_age_s: PositiveInt = 86400
    api_key_env: str | None = None
    backend_api_key_env: str | None = None
    admin_api_key_env: str | None = None
    topology_file: str | None = None

    @field_validator("request_timeout_s", "poll_interval_s", "poll_timeout_s", "health_ttl_s")
    @classmethod
    def duration(cls, value):
        if not math.isfinite(value) or value <= 0:
            raise ValueError("duration must be positive and finite")
        return value

    @model_validator(mode="after")
    def topology(self):
        if self.topology_file is None and not (self.prefills and self.decodes):
            raise ValueError("static configurations require at least one prefill and decode worker")
        if self.health_ttl_s <= self.poll_interval_s:
            raise ValueError("health_ttl_s must exceed poll_interval_s")
        if bool(self.max_pending) != bool(self.max_queue_wait_ms):
            raise ValueError("max_pending and max_queue_wait_ms must both be enabled or disabled")
        if self.max_decode_waiting is not None and not self.max_pending:
            raise ValueError("max_decode_waiting requires a bounded pending queue")
        if self.direct_decode_min_savings_ms is not None and self.vllm_release != "0.27.1":
            raise ValueError("local decode execution is supported only with vLLM 0.27.1")
        if self.prefix_wait_ms and (self.prefix_wait_ms >= self.max_queue_wait_ms or self.policy != "kv-aware"):
            raise ValueError("prefix_wait_ms requires kv-aware routing and a longer queue wait budget")
        return self

    @classmethod
    def load(cls, path):
        path = Path(path)
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        if isinstance(raw, dict) and raw.get("topology_file") is not None:
            if "prefills" in raw or "decodes" in raw:
                raise ValueError("configure inline workers or topology_file")
            if not isinstance(raw["topology_file"], str) or not raw["topology_file"]:
                raise ValueError("topology_file must be a nonempty path")
            raw["topology_file"] = str((path.resolve().parent / raw["topology_file"]).resolve())
            raw.update(WorkerTopology.read(raw["topology_file"]).model_dump())
        config = cls.model_validate(raw)
        if config.cost_profile is not None:
            config.cost_profile = str((path.resolve().parent / config.cost_profile).resolve())
        return config


class StreamOptions(StrictModel):
    include_usage: bool = False


class Sampling(StrictModel):
    model: str
    stream: bool = False
    stream_options: StreamOptions | None = None
    temperature: float = Field(default=1.0, ge=0, allow_inf_nan=False)
    top_p: float = Field(default=1.0, gt=0, le=1, allow_inf_nan=False)
    top_k: int = Field(default=-1, ge=-1)
    seed: int | None = None
    stop: str | list[str] | None = None
    ignore_eos: bool = False

    @field_validator("top_k")
    @classmethod
    def valid_top_k(cls, value):
        if value == 0:
            raise ValueError("top_k must be -1 or positive")
        return value

    @model_validator(mode="after")
    def streaming_options(self):
        if self.stream_options is not None and not self.stream:
            raise ValueError("stream_options requires stream=true")
        return self


class Completion(Sampling):
    prompt: str | list[Annotated[int, Field(strict=True, ge=0)]]
    max_tokens: PositiveInt = 16

    @field_validator("prompt")
    @classmethod
    def nonempty(cls, value):
        if not value:
            raise ValueError("prompt must be nonempty")
        return value


class TextPart(StrictModel):
    type: Literal["text"]
    text: str


class ChatMessage(StrictModel):
    role: Literal["system", "developer", "user", "assistant"]
    content: str | Annotated[list[TextPart], Field(min_length=1)]
    name: str | None = Field(default=None, min_length=1, max_length=64)


class ChatCompletion(Sampling):
    messages: list[ChatMessage] = Field(min_length=1)
    max_tokens: PositiveInt | None = None
    max_completion_tokens: PositiveInt | None = None

    @model_validator(mode="after")
    def one_token_limit(self):
        if self.max_tokens is not None and self.max_completion_tokens is not None:
            raise ValueError("set only one of max_tokens and max_completion_tokens")
        return self

    @property
    def output_tokens(self):
        return self.max_completion_tokens or self.max_tokens or 16

    def completion_payload(self, tokens):
        payload = self.model_dump(exclude_none=True, exclude={"messages", "max_completion_tokens"})
        return dict(payload, prompt=tokens, max_tokens=self.output_tokens)
