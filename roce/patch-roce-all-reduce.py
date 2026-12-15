#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The RoCEnante adapter's hooks, applied to an image's own vLLM files.

local-inference-lab/vllm#597 builds its adapter into a slot the fork has
and upstream does not; this follows upstream's FlashInfer PCIe IPC slot
instead, as a slot of its own, `roce_ar_comm`, constructed only when
VLLM_ENABLE_ROCE_ALLREDUCE=1:

- cuda_communicator.py: construction for the `tp` group, dispatch ahead of
  every other all-reduce backend, the all-gather hook, the backend list,
  and closing it;
- parallel_state.py: its capture context in graph_capture;
- gpu_worker.py: the fail-stop health check once a step's output is on the
  host.

Each anchor must occur exactly once, so a vLLM that moves one stops the
build instead of serving a half-hooked adapter.

Usage: patch-roce-all-reduce.py <dir with the image's three files> <out dir>
"""
import ast
import os
import sys

EDITS = {
    "cuda_communicator.py": [
        ("        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None\n",
         "        self.fi_pcie_ipc_ar_comm: FlashInferPcieIpcAllReduce | None = None\n"
         "        self.roce_ar_comm = None\n"),
        ("        if self.use_aiter_allreduce and self.world_size > 1:\n",
         "        if use_custom_allreduce and self.world_size > 1 and self.device_group is not None:\n"
         "            from vllm.distributed.device_communicators import b12x_roce_all_reduce\n"
         "\n"
         "            if b12x_roce_all_reduce.enabled():\n"
         "                self.roce_ar_comm = b12x_roce_all_reduce.B12xRoceAllReduce(\n"
         "                    group=self.cpu_group,\n"
         "                    device_group=self.device_group,\n"
         "                    device=self.device,\n"
         "                )\n"
         "\n"
         "        if self.use_aiter_allreduce and self.world_size > 1:\n"),
        ("    def all_reduce(self, input_):\n        fi_ar_comm = self.fi_ar_comm\n",
         "    def all_reduce(self, input_):\n"
         "        roce_ar_comm = self.roce_ar_comm\n"
         "        if roce_ar_comm is not None and roce_ar_comm.should_custom_ar(input_):\n"
         "            return roce_ar_comm.all_reduce(input_)\n"
         "        fi_ar_comm = self.fi_ar_comm\n"),
        ("        if dim == 0 and should_nccl_symm_mem_ag_rs():\n"
         "            return self._all_gather_symm_mem(input_.contiguous())\n\n"
         "        pynccl_comm = self.pynccl_comm\n",
         "        roce_ar_comm = self.roce_ar_comm\n"
         "        if roce_ar_comm is not None and roce_ar_comm.should_all_gather(input_, dim):\n"
         "            return roce_ar_comm.all_gather(input_, dim)\n"
         "        if dim == 0 and should_nccl_symm_mem_ag_rs():\n"
         "            return self._all_gather_symm_mem(input_.contiguous())\n\n"
         "        pynccl_comm = self.pynccl_comm\n"),
        ('            "FLASHINFER_PCIE_IPC",\n            "FLASHINFER",\n',
         '            "B12X_ROCENANTE",\n            "FLASHINFER_PCIE_IPC",\n            "FLASHINFER",\n'),
        ("        enabled_ar_backends: list[str] = []\n",
         "        enabled_ar_backends: list[str] = []\n"
         "        if self.roce_ar_comm is not None and not self.roce_ar_comm.disabled:\n"
         '            enabled_ar_backends.append("B12X_ROCENANTE")\n'),
        ("            self.fi_pcie_ipc_ar_comm.destroy()\n            self.fi_pcie_ipc_ar_comm = None\n",
         "            self.fi_pcie_ipc_ar_comm.destroy()\n            self.fi_pcie_ipc_ar_comm = None\n"
         "        if self.roce_ar_comm is not None:\n"
         "            self.roce_ar_comm.close()\n"
         "            self.roce_ar_comm = None\n"),
    ],
    "parallel_state.py": [
        ("        maybe_aiter_ar_context = nullcontext()\n",
         "        maybe_aiter_ar_context = nullcontext()\n"
         "        maybe_roce_context: AbstractContextManager[Any] = nullcontext()\n"),
        ("                if fi_pcie_ipc_ar_comm is not None:\n"
         "                    maybe_fi_pcie_ipc_context = fi_pcie_ipc_ar_comm.capture()\n",
         "                if fi_pcie_ipc_ar_comm is not None:\n"
         "                    maybe_fi_pcie_ipc_context = fi_pcie_ipc_ar_comm.capture()\n"
         "                roce_ar_comm = getattr(self.device_communicator, \"roce_ar_comm\", None)\n"
         "                if roce_ar_comm is not None:\n"
         "                    maybe_roce_context = roce_ar_comm.capture()\n"),
        ("            maybe_aiter_ar_context,\n        ):\n            yield graph_capture_context\n",
         "            maybe_aiter_ar_context,\n            maybe_roce_context,\n"
         "        ):\n            yield graph_capture_context\n"),
    ],
    "gpu_worker.py": [
        ("\nclass Worker(WorkerBase):\n",
         '''
def _roce_health_check():
    comm = getattr(get_tp_group().device_communicator, "roce_ar_comm", None)
    return None if comm is None or comm.disabled else comm.check_health


class _RoceCheckedAsyncOutput(AsyncModelRunnerOutput):
    """An asynchronous output whose completion is followed by the RoCEnante check."""

    def __init__(self, inner: AsyncModelRunnerOutput, check: Callable[[], None]) -> None:
        self._inner = inner
        self._check = check

    def get_output(self) -> ModelRunnerOutput:
        output = self._inner.get_output()
        self._check()
        return output

    def get_kv_connector_output(self):
        return self._inner.get_kv_connector_output()


def _roce_guarded(output):
    """Raise before a step's output leaves the worker if a RoCEnante wait
    timed out. A synchronous output is on the host, so every collective of
    the step has completed; an asynchronous one is checked once it is."""
    check = _roce_health_check()
    if check is None:
        return output
    if isinstance(output, AsyncModelRunnerOutput):
        return _RoceCheckedAsyncOutput(output, check)
    check()
    return output


class Worker(WorkerBase):
'''),
        ("        return self.model_runner.sample_tokens(grammar_output)\n",
         "        return _roce_guarded(self.model_runner.sample_tokens(grammar_output))\n"),
        ("                output, ModelRunnerOutput | AsyncModelRunnerOutput | NoneType\n"
         "            ):\n                return output\n",
         "                output, ModelRunnerOutput | AsyncModelRunnerOutput | NoneType\n"
         "            ):\n                return _roce_guarded(output)\n"),
    ],
}


def main():
    src_dir, out_dir = sys.argv[1:]
    patched = {}
    for name, edits in EDITS.items():
        src = open(os.path.join(src_dir, name)).read()
        for i, (old, new) in enumerate(edits):
            count = src.count(old)
            if count != 1:
                sys.exit(f"{name}: anchor {i} occurs {count} times, not once:\n{old[:200]}")
            src = src.replace(old, new)
        ast.parse(src)
        patched[name] = src
    os.makedirs(out_dir, exist_ok=True)
    for name, src in patched.items():
        with open(os.path.join(out_dir, name), "w") as f:
            f.write(src)


if __name__ == "__main__":
    main()
