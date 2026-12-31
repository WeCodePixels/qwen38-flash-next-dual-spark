# vLLM patches

Ports of vLLM pull requests to v0.36.0, changed where that version needed it.
All are derived from vLLM (Apache-2.0, copyright contributors to the vLLM
project) and carry only the changes under `vllm/`: the pull requests' tests and
docs are left out. `build.sh` applies them in this order, without fuzz, to the
files in the image.

States were checked on GitHub on 2026-12-30.

1. **`dflash-vllm66787.patch`**:
   [vllm#66787](https://github.com/vllm-project/vllm/pull/66787) by mercant1982,
   which also credits Harry-2546 and Lucky-Lodhi2004. Closed on 2026-12-14 without
   being merged.
   [vllm#72364](https://github.com/vllm-project/vllm/pull/72364) covers the same
   ground and was merged on 2026-12-18, too late for 0.36.0. Lets this model use a
   DFlash drafter and hands the drafter the hidden states it was trained on: each
   tapped layer's output, averaged over the HyperConnection streams.
2. **`hc-fp8-vllm72110.patch`**:
   [vllm#72279](https://github.com/vllm-project/vllm/pull/72279) (open) and
   [vllm#72110](https://github.com/vllm-project/vllm/pull/72110) (open, draft,
   built on the first), both by kirillbilchenko. The first lets the
   HyperConnection projections be quantized, the second adds FP8 kernels for them
   on the GB10. The port leaves out the change to `nvidia/mtp.py`, so it is for
   DFlash drafting, not for the checkpoint's own MTP layer.
3. **`dflash-draft-head-vllm71743.patch`**:
   [vllm#71743](https://github.com/vllm-project/vllm/pull/71743) by yeh-sudo,
   open. Adds `draft_lm_head_quantization` for DFlash 2: the drafter gets its own
   quantized copy of the output head. The port leaves out the pull request's
   change to kernel priorities on other GPUs.
4. **`qsa-sm121-vllm74416.patch`**:
   [vllm#74416](https://github.com/vllm-project/vllm/pull/74416) by TimRen01,
   merged on 2026-12-16, a day after 0.36.0 branched. Lets the DGX Spark's GPU use
   the FP8 sparse attention kernels and tunes them for it. Unchanged from the pull
   request.

[vllm#71242](https://github.com/vllm-project/vllm/pull/71242), which more than 4
drafts need, was a fourth port here for 0.35.0. 0.36.0 includes it.
