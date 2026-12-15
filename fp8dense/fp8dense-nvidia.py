#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later
"""NVIDIA's NVFP4 Qwen3.8-Flash-Next with its bf16 dense projections in FP8
(per output channel, activations quantized per token at runtime): MiaAI's
files/fp8dense converter, for NVIDIA's checkpoint.

Rewrites every shard with a dense projection, hard-links the rest, and adds
the new FP8 layers to NVIDIA's quantized_layers. The HyperConnection
projections and lm_head stay bf16, as stock vLLM cannot load them in FP8.
This recipe quantizes the former at load instead, with --quantization-config.

Runs in the vLLM image, CPU only, with MiaAI's files/fp8dense on /work:
  fp8dense-nvidia.py --src <snapshot dir> --dst <snapshot dir>
"""
import argparse
import fnmatch
import json
import os
import sys

sys.path.insert(0, "/work")
import make_fp8_dense_checkpoint as miaai  # noqa: E402

miaai.QUANT_PATTERNS = [p for p in miaai.QUANT_PATTERNS
                        if "hyper_connection" not in p and p != "lm_head.weight"]

# NVIDIA excludes whole modules by wildcard, the projections now FP8 among
# them; these are the bf16 parts under those wildcards that stay excluded.
DROPPED_EXCLUDES = ("*.self_attn*", "*.linear_attn*", "*.mlp.shared_expert*")
KEPT_BF16 = ["*.self_attn.indexer.*", "*.self_attn.q_norm", "*.self_attn.k_norm",
             "*.linear_attn.in_proj_a", "*.linear_attn.in_proj_b", "*.linear_attn.in_proj_ba",
             "*.linear_attn.conv1d", "*.linear_attn.norm"]


def link(src, dst):
    target = os.path.realpath(src)
    if os.path.lexists(dst):
        os.unlink(dst)
    os.link(target, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    args = ap.parse_args()
    src, dst = os.path.abspath(args.src), os.path.abspath(args.dst)
    os.makedirs(dst, exist_ok=True)

    index = json.load(open(f"{src}/model.safetensors.index.json"))
    weight_map = {}
    fp8_layers = []
    stats = {}
    for f in sorted(set(index["weight_map"].values())):
        hdr, _ = miaai.read_header(f"{src}/{f}")
        if not any(miaai.matches_quant(n) for n in hdr if n != "__metadata__"):
            link(f"{src}/{f}", f"{dst}/{f}")
            weight_map.update({n: f for n in hdr if n != "__metadata__"})
            print(f"linked {f}", flush=True)
            continue
        done = os.path.exists(f"{dst}/{f}")
        print(f"{'keeping' if done else 'converting'} {f}", flush=True)
        entries = miaai.convert_shard(f"{src}/{f}", f"{dst}/{f}", stats, dry_run=done)
        for name, dtype in entries:
            weight_map[name] = f
            if dtype == "F8_E4M3" and name.endswith(".weight") and miaai.matches_quant(name):
                fp8_layers.append(name[: -len(".weight")])

    for x in os.listdir(src):
        if not x.endswith(".safetensors") and x not in (
                "config.json", "hf_quant_config.json", "model.safetensors.index.json"):
            link(f"{src}/{x}", f"{dst}/{x}")

    cfg = json.load(open(f"{src}/config.json"))
    hfq = json.load(open(f"{src}/hf_quant_config.json"))
    qc = cfg["quantization_config"]
    layers = dict(qc["quantized_layers"])
    layers.update({n: {"quant_algo": "FP8_PER_CHANNEL_PER_TOKEN"} for n in fp8_layers})
    ignore = [x for x in qc["ignore"]
              if not any(fnmatch.fnmatchcase(x, p) for p in DROPPED_EXCLUDES)
              or x.endswith("shared_expert_gate")]
    ignore += [x for x in KEPT_BF16 if x not in ignore]
    qc.update(ignore=ignore, quantized_layers=layers)
    hfq["quantization"].update(exclude_modules=ignore, quantized_layers=layers)
    json.dump(cfg, open(f"{dst}/config.json", "w"), indent=2)
    json.dump(hfq, open(f"{dst}/hf_quant_config.json", "w"), indent=2)
    total = sum(os.path.getsize(f"{dst}/{f}") for f in set(weight_map.values()))
    json.dump({"metadata": {"total_size": total}, "weight_map": dict(sorted(weight_map.items()))},
              open(f"{dst}/model.safetensors.index.json", "w"), indent=2)

    print(f"{len(fp8_layers)} dense projections in FP8, {len(ignore)} exclude patterns", flush=True)
    for name, s in sorted(stats.items(), key=lambda kv: -kv[1]["rel_rmse"])[:5]:
        print(f"  relative RMSE {s['rel_rmse']:.4f}  {name}", flush=True)


if __name__ == "__main__":
    main()
