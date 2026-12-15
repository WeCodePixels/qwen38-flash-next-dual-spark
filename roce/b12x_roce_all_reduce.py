# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""RoCEnante: the b12x one-shot RoCE collectives for multi-node TP on DGX Spark.

local-inference-lab/vllm#597's adapter, ported to vLLM 0.35 and the runtime
FlashInfer 0.7.6 archives as ``b12x.comm.roce``. That runtime keeps
API_VERSION 1 but runs a collective only through a prepared plan
(``b12x.preparation``), so this prepares one at initialization, on every
rank and outside any capture, and passes it to each call. The settings come
from the environment rather than vllm.envs:

- VLLM_ENABLE_ROCE_ALLREDUCE=1 enables it for tensor-parallel groups that
  span nodes;
- VLLM_ROCE_ALLREDUCE_MAX_SIZE (2MB) and VLLM_ROCE_ALLGATHER_MAX_SIZE
  (16MB): larger collectives stay on NCCL.

Any rank that cannot take part disables it on every rank, at initialization
only. Dispatch depends on dtype, shape, contiguity and size, never on
pointers, so every rank routes a collective the same way. A wait that times
out poisons the runtime rather than falling back, and ``check_health``,
which the worker calls once a step's output is on the host, raises.
"""

from __future__ import annotations

import os
import re
import socket
from contextlib import contextmanager

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.distributed.parallel_state import in_the_same_node_as
from vllm.logger import init_logger

logger = init_logger(__name__)

REQUIRED_B12X_ROCE_API_VERSION = 1
DTYPES = ("bfloat16", "float16", "float32")


def enabled() -> bool:
    return os.getenv("VLLM_ENABLE_ROCE_ALLREDUCE", "0") == "1"


def _parse_byte_size(value: str) -> int:
    m = re.fullmatch(r"\s*(\d+)\s*([KMG]?)I?B?\s*", value.upper())
    if m is None:
        raise ValueError(f"not a byte size: {value!r}")
    return int(m.group(1)) * 1024 ** " KMG".index(m.group(2) or " ")


class B12xRoceAllReduce:
    """Route eligible tensor-parallel all-reduces and all-gathers to ``b12x.comm.roce``."""

    backend_name = "B12X_ROCENANTE"

    def __init__(
        self,
        group: ProcessGroup,
        device_group: ProcessGroup | None,
        device: torch.device,
    ) -> None:
        self.disabled = True
        self.group = group
        self.device = device
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        self._runtime = None
        self._plan = None
        self._announced = False
        self._announced_gather = False

        if device_group is None:
            logger.warning("RoCEnante requires a CUDA process group.")
            return
        if all(in_the_same_node_as(group, source_rank=0)):
            logger.info("RoCEnante skipped: group is single-node.")
            return

        # Vote before the collective constructor, so that a rank that cannot
        # take part disables it everywhere instead of leaving its peers in
        # the runtime's setup exchange.
        reason, limits = self._local_capability()
        votes = [None] * self.world_size
        dist.all_gather_object(votes, (reason, limits, socket.gethostname()), group=group)
        verdict = self._verdict(votes)
        if verdict is not None:
            logger.warning("RoCEnante disabled on every rank: %s", verdict)
            return
        max_size, max_gather = limits
        hosts = [host for _, _, host in votes]

        try:
            from b12x.comm import roce
            from b12x.preparation import PreparedCall, prepare_default

            # The setup exchange goes over the CPU (gloo) group: a torch NCCL
            # group would cost ~3.4 GB of unified memory per rank on a Spark.
            self._runtime = roce.AllReduce.from_exchange_group(
                exchange_group=group,
                device=device,
                max_size=max_size,
                max_gather_bytes=max_gather,
            )
            query = roce.query_from_runtime(
                self._runtime,
                surface="AllReduce.all_reduce",
                call={"dtypes": DTYPES},
                topology="roce_rdma",
                peer_hosts=hosts,
            )
            self._plan = roce.plan(query, runtime=self._runtime)
            prepare_default(self._plan.request(
                name="vllm-tp-rocenante",
                prepare_call=lambda state: PreparedCall(run=lambda: None),
            ))
        except Exception as exc:  # noqa: BLE001 - reported through the vote below
            failure = f"rank {self.rank}: {exc}"
        else:
            failure = None
        # Preparation is local, so a rank that failed it must take its peers
        # with it, or they would wait on it at their first collective.
        failures = [None] * self.world_size
        dist.all_gather_object(failures, failure, group=group)
        failures = [f for f in failures if f]
        if failures:
            logger.warning("RoCEnante initialization failed: %s", "; ".join(failures))
            self.close()
            return
        self.disabled = False
        if self.rank == 0:
            logger.info(
                "Using RoCEnante (b12x one-shot RoCE collectives): world=%d, hcas=%s, "
                "all-reduce max=%d bytes, all-gather shard max=%d bytes.",
                self.world_size,
                ",".join(self._runtime.hca_names),
                max_size,
                max_gather,
            )

    def _local_capability(self) -> tuple[str | None, tuple[int, int] | None]:
        """This rank's reason not to take part, or None, and its parsed limits."""
        # Anything raised here would leave the peers waiting in the vote.
        try:
            from b12x.comm import roce
            import b12x.preparation  # noqa: F401 - needed by __init__
        except ImportError as exc:
            return f"b12x is not importable: {exc}", None
        api = getattr(roce, "API_VERSION", None)
        if api != REQUIRED_B12X_ROCE_API_VERSION:
            return f"b12x.comm.roce API version {api}, adapter needs {REQUIRED_B12X_ROCE_API_VERSION}", None
        try:
            supported = roce.is_supported(self.device)
        except Exception as exc:  # noqa: BLE001 - reported through the vote
            return f"b12x.comm.roce.is_supported raised: {exc}", None
        if not supported:
            return "needs an integrated GPU with an active RDMA device", None
        try:
            limits = (
                _parse_byte_size(os.getenv("VLLM_ROCE_ALLREDUCE_MAX_SIZE", "2MB")),
                _parse_byte_size(os.getenv("VLLM_ROCE_ALLGATHER_MAX_SIZE", "16MB")),
            )
        except ValueError as exc:
            return f"invalid RoCEnante size limit: {exc}", None
        return None, limits

    @staticmethod
    def _verdict(votes) -> str | None:
        failures = [f"rank {i}: {r}" for i, (r, _, _) in enumerate(votes) if r]
        if failures:
            return "; ".join(failures)
        reference = votes[0][1]
        differing = [f"rank {i}: {lim}" for i, (_, lim, _) in enumerate(votes) if lim != reference]
        if differing:
            return f"size limits differ (rank 0: {reference}; " + "; ".join(differing) + ")"
        return None

    def check_health(self) -> None:
        """Raise if a wait timed out or the proxy died."""
        if not self.disabled and self._runtime is not None:
            self._runtime.check_health()

    def should_custom_ar(self, inp: torch.Tensor) -> bool:
        return not self.disabled and self._runtime.should_allreduce(inp)

    def all_reduce(self, inp: torch.Tensor) -> torch.Tensor:
        if not self._announced:
            self._announced = True
            (logger.info if self.rank == 0 else logger.debug)(
                "RoCEnante all-reduce is live: first routed all-reduce is %d bytes (%s).",
                inp.numel() * inp.element_size(),
                str(inp.dtype).replace("torch.", ""),
            )
        return self._runtime.all_reduce(inp, plan=self._plan)

    def should_all_gather(self, inp: torch.Tensor, dim: int) -> bool:
        return not self.disabled and self._runtime.should_all_gather(inp, dim)

    def all_gather(self, inp: torch.Tensor, dim: int) -> torch.Tensor:
        """Concatenate along ``dim`` (0 or last) directly in the output layout."""
        if not self._announced_gather:
            self._announced_gather = True
            (logger.info if self.rank == 0 else logger.debug)(
                "RoCEnante all-gather is live: first routed shard is %s %s along dim %d.",
                tuple(inp.shape),
                str(inp.dtype).replace("torch.", ""),
                dim,
            )
        return self._runtime.all_gather(inp, dim=dim, plan=self._plan)

    @contextmanager
    def capture(self):
        """Drop the runtime's cross-stream ordering for the capture: an event
        recorded outside a capture cannot be waited on inside one."""
        if self.disabled:
            yield
            return
        with self._runtime.capture():
            yield

    def close(self) -> None:
        if self._runtime is not None:
            self._runtime.close()
            self._runtime = None
        self.disabled = True
