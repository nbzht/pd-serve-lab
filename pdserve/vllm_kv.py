"""Read live vLLM v0.34.0 KV replay frames and feed the placement router."""

from dataclasses import dataclass
from hashlib import sha256
from time import monotonic

from .model import integer


END_SEQUENCE = b"\xff" * 8


def block_id(value):
    if type(value) is bytes and value:
        return f"b:{value.hex()}"
    if type(value) is int and 0 <= value < 2**64:
        return f"i:{value}"
    raise ValueError("invalid vLLM external block hash")


@dataclass(frozen=True)
class Batch:
    sequence: int
    digest: bytes
    events: list[dict]


def decode_batch(sequence, payload, decoder):
    raw = decoder(payload)
    if not isinstance(raw, list) or len(raw) not in (2, 3) or not isinstance(raw[1], list):
        raise ValueError("invalid vLLM KVEventBatch")
    if len(raw) == 3 and (raw[2] is not None and (type(raw[2]) is not int or raw[2] != 0)):
        raise ValueError("this bridge expects data-parallel rank 0")
    if not all(isinstance(event, dict) for event in raw[1]):
        raise ValueError("invalid vLLM KV event")
    return Batch(sequence, sha256(payload).digest(), raw[1])


class ReplayClient:
    """Fetch a contiguous suffix from the vLLM ZMQ ROUTER using a DEALER."""

    def __init__(self, endpoint, topic, timeout=5.0):
        self.endpoint = endpoint
        self.topic = topic.encode("utf-8")
        self.timeout = timeout

    def fetch(self, start):
        try:
            import msgspec
            import zmq
        except ImportError as exc:
            raise RuntimeError("vLLM KV replay requires msgspec and pyzmq") from exc

        deadline = monotonic() + self.timeout
        decoder = msgspec.msgpack.Decoder()
        batches = []
        try:
            with zmq.Context.instance().socket(zmq.DEALER) as socket:
                socket.setsockopt(zmq.LINGER, 0)
                socket.connect(self.endpoint)
                socket.send_multipart([b"", start.to_bytes(8, "big")])
                while (remaining := deadline - monotonic()) > 0 and socket.poll(max(1, int(remaining * 1000))):
                    frames = socket.recv_multipart()
                    if len(frames) != 4 or frames[0] != b"" or len(frames[2]) != 8:
                        raise ValueError("invalid vLLM replay frame")
                    _, topic, sequence, payload = frames
                    if (topic, sequence, payload) == (b"", END_SEQUENCE, b""):
                        return batches
                    if topic != self.topic or sequence == END_SEQUENCE:
                        raise ValueError("unexpected vLLM KV replay topic or end marker")
                    batches.append(decode_batch(int.from_bytes(sequence, "big"), payload, decoder.decode))
        except (zmq.ZMQError, msgspec.DecodeError) as exc:
            raise RuntimeError(f"vLLM KV replay failed: {exc}") from exc
        raise TimeoutError("vLLM KV replay ended without a terminator before the deadline")


def apply_events(blocks, events, block_tokens):
    for event in events:
        kind = event.get("type")
        if kind == "AllBlocksCleared":
            blocks.clear()
            continue
        if kind not in ("BlockStored", "BlockRemoved"):
            raise ValueError(f"unsupported vLLM KV event {kind!r}")
        if event.get("medium") != "GPU" or event.get("locality") == "REMOTE":
            continue
        group = event.get("group_idx")
        if group is not None and (type(group) is not int or group != 0):
            raise ValueError("only a single KV-cache group is supported")
        if kind == "BlockStored" and event.get("block_size") != block_tokens:
            raise ValueError("vLLM event block_size differs from the placement block size")
        hashes = event.get("block_hashes")
        if not isinstance(hashes, list):
            raise ValueError("vLLM block_hashes must be a list")
        ids = [block_id(value) for value in hashes]
        if kind == "BlockStored":
            blocks.update(ids)
        else:
            blocks.difference_update(ids)


class VllmKvFeed:
    """Update one router worker from a single vLLM publisher generation."""

    def __init__(self, router, client, *, worker_id, namespace, block_tokens, epoch=1, prefill_us_per_token=10):
        integer(block_tokens, "block_tokens", 1)
        integer(epoch, "epoch")
        integer(prefill_us_per_token, "prefill_us_per_token", 1)
        self.router = router
        self.client = client
        self.worker_id = worker_id
        self.namespace = namespace
        self.block_tokens = block_tokens
        self.epoch = epoch
        self.prefill_us_per_token = prefill_us_per_token
        self.last_batch = None
        self.cached = set()
        self.revision = -1

    def _update_router(self, at_us, queue_us, ready, blocks):
        revision = self.revision + 1
        update = {"worker_id": self.worker_id, "epoch": self.epoch, "seq": revision,
                  "at_us": at_us, "queue_us": queue_us, "ready": ready}
        if self.revision < 0:
            update.update(type="snapshot", namespace=self.namespace, block_tokens=self.block_tokens,
                          prefill_us_per_token=self.prefill_us_per_token, host_read_us_per_token=0,
                          remote_read_us_per_token=0, blocks={"gpu": sorted(blocks)})
        else:
            update.update(type="delta", add={"gpu": sorted(blocks - self.cached)},
                          remove={"gpu": sorted(self.cached - blocks)})
        if self.router.apply(update) != "applied":
            raise RuntimeError(f"router rejected the KV feed revision for {self.worker_id!r}")
        self.revision = revision

    def sync(self, *, at_us, queue_us):
        """Refresh residency and load, fencing the worker on replay failure."""
        integer(at_us, "at_us")
        integer(queue_us, "queue_us")
        anchor = self.last_batch
        start = anchor[0] if anchor is not None else 0
        blocks = self.cached.copy()
        try:
            batches = self.client.fetch(start)
            if anchor is not None:
                if not batches or (batches[0].sequence, batches[0].digest) != anchor:
                    raise ValueError("vLLM replay anchor changed or expired; start a new feed epoch from sequence 0")
            for offset, batch in enumerate(batches):
                if batch.sequence != start + offset:
                    raise ValueError(f"vLLM KV replay sequence gap at {start + offset}")
                if anchor is None or offset:
                    apply_events(blocks, batch.events, self.block_tokens)
        except (OSError, ValueError, RuntimeError):
            self._update_router(at_us, queue_us, False, self.cached)
            raise
        self._update_router(at_us, queue_us, True, blocks)
        self.cached = blocks
        if batches:
            self.last_batch = (batches[-1].sequence, batches[-1].digest)
        return {"sequence": self.last_batch[0] if self.last_batch is not None else None,
                "gpu_blocks": len(self.cached)}
