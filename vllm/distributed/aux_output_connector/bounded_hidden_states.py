# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import torch

from vllm.distributed.aux_output_connector.activation_archive import ActivationArchive
from vllm.logger import init_logger
from vllm.model_executor.models.interfaces import supports_eagle3

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.worker.gpu.input_batch import InputBatch

logger = init_logger(__name__)


@dataclass
class TransferSlot:
    device: torch.Tensor
    host: torch.Tensor
    ready: torch.cuda.Event
    copied: torch.cuda.Event
    write: Future | None = None


class BoundedHiddenStatesConnector:
    """Record post-layer residuals from each real forward, in execution order."""

    def __init__(self, config: "VllmConfig", model: torch.nn.Module, device):
        cfg = config.aux_output_config
        target = config.model_config
        if not supports_eagle3(model):
            raise ValueError("Model does not expose auxiliary residual-stream layers")
        self.layers = target.get_total_num_hidden_layers()
        model.set_aux_hidden_state_layers(tuple(range(1, self.layers + 1)))
        self.width = target.get_hidden_size()
        assert isinstance(target.dtype, torch.dtype)
        self.dtype = target.dtype
        self.row_bytes = 4 + self.width * self.layers * self.dtype.itemsize
        self.capacity = min(
            cfg.activation_buffer_bytes // (2 * self.row_bytes),
            config.scheduler_config.max_num_batched_tokens,
        )
        if self.capacity < 1:
            raise ValueError("activation_buffer_bytes must fit at least two token rows")
        size = self.capacity * self.row_bytes
        self.slots = [
            TransferSlot(
                torch.empty(size, dtype=torch.uint8, device=device),
                torch.empty(size, dtype=torch.uint8, device="cpu", pin_memory=True),
                torch.cuda.Event(),
                torch.cuda.Event(),
            )
            for _ in range(2)
        ]
        self.copy_stream = torch.cuda.Stream(device=device)
        self.writer = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="activations"
        )
        assert cfg.activation_capture_dir is not None
        self.archive = ActivationArchive(
            cfg.activation_capture_dir,
            dict(
                model=target.model,
                revision=target.revision,
                layers=list(range(1, self.layers + 1)),
                hidden_size=self.width,
                dtype=str(self.dtype),
            ),
            self.row_bytes,
        )
        logger.info("Recording residual streams in %s", self.archive.path)
        self.submitted = 0
        self.chunks = 0
        self.blocked_seconds = 0.0
        self.started = perf_counter()

    def _persist(self, slot: TransferSlot, size: int, spans):
        slot.copied.synchronize()
        self.archive.append(spans, memoryview(slot.host[:size].numpy()))

    def capture(self, batch: "InputBatch", states: list[torch.Tensor]):
        self.submitted += batch.num_tokens
        if len(states) != self.layers or any(
            t.dtype != self.dtype
            or t.ndim != 2
            or t.shape[0] < batch.num_tokens
            or t.shape[1] != self.width
            for t in states
        ):
            raise ValueError("Model returned incomplete or non-native activation rows")
        req = 0
        boundaries = batch.query_start_loc_np
        if boundaries[batch.num_reqs] != batch.num_tokens:
            raise ValueError("Batch request boundaries do not cover activation rows")
        for start in range(0, batch.num_tokens, self.capacity):
            end = min(start + self.capacity, batch.num_tokens)
            count = end - start
            spans = []
            cursor = start
            while cursor < end:
                limit = min(end, int(boundaries[req + 1]))
                pos = (
                    int(batch.num_computed_tokens_np[req])
                    + cursor
                    - int(boundaries[req])
                )
                spans.append((batch.req_ids[req], pos, limit - cursor))
                cursor = limit
                if cursor == boundaries[req + 1]:
                    req += 1

            slot = self.slots[self.chunks % len(self.slots)]
            if slot.write is not None:
                before = perf_counter()
                slot.write.result()
                self.blocked_seconds += perf_counter() - before
            size = self.row_bytes * count
            # Snapshot reusable graph outputs on the producer stream before replay.
            slot.device[: count * 4].view(torch.int32).copy_(batch.input_ids[start:end])
            snapshot = (
                slot.device[count * 4 : size]
                .view(self.dtype)
                .view(count, self.layers, self.width)
            )
            torch.stack([t[start:end] for t in states], dim=1, out=snapshot)
            slot.ready.record()
            with torch.cuda.stream(self.copy_stream):
                self.copy_stream.wait_event(slot.ready)
                slot.host[:size].copy_(slot.device[:size], non_blocking=True)
                slot.copied.record()
            slot.write = self.writer.submit(self._persist, slot, size, spans)
            self.chunks += 1

    def close(self):
        self.writer.shutdown(wait=True)
        try:
            for slot in self.slots:
                if slot.write is not None:
                    slot.write.result()
            self.archive.finish(
                self.submitted,
                dict(
                    pinned_bytes=len(self.slots) * self.capacity * self.row_bytes,
                    slot_wait_seconds=self.blocked_seconds,
                    elapsed_seconds=perf_counter() - self.started,
                ),
            )
        finally:
            self.archive.close()
