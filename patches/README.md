# vLLM patches

Ports of vLLM pull requests to v0.35.0, changed where that version needed it.
All are derived from vLLM (Apache-2.0, copyright contributors to the vLLM
project) and carry only the changes under `vllm/`: the pull requests' tests and
docs are left out. `build.sh` applies them in this order, without fuzz, to the
files in the image.

States were checked on GitHub on 2026-12-15.

1. **`dflash-vllm66787.patch`**:
   [vllm#66787](https://github.com/vllm-project/vllm/pull/66787) by mercant1982,
   which also credits Harry-2546 and Lucky-Lodhi2004. Closed on 2026-12-14 without
   being merged.
   [vllm#72364](https://github.com/vllm-project/vllm/pull/72364) covers the same
   ground. Lets this model use a DFlash drafter and hands the drafter the hidden
   states it was trained on: each tapped layer's output, averaged over the
   HyperConnection streams.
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
4. **`qsa-ring-vllm71242.patch`**:
   [vllm#71242](https://github.com/vllm-project/vllm/pull/71242) by
   peakcrosser7, merged on 2026-12-02. 0.35.0 was released later but branched the
   day before, so it does not have it. Rounds the sparse attention's key ring up
   to a power of two. Without it vLLM stops at start with more than 4 drafts. The
   port adds one log line.
