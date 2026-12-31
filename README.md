# Qwen3.8-Flash-Next on two DGX Sparks, with vLLM and DFlash 2

Serves NVIDIA's NVFP4 of
[Qwen3.8-Flash-Next](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4)
from two DGX Sparks joined by one ConnectX-7 cable. It is the stock `vllm/vllm-openai:v0.36.0` image with a few of its Python
files patched and mounted over, not a custom build.

- **Drafting:** incoai's
  [DFlash 2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2),
  6 tokens a step
- **Context:** 262,144 tokens, the model's native length, with a KV cache of
  about 2M tokens shared by up to 16 requests
- **API:** OpenAI-compatible, with tool calls, reasoning and image input

Performance:

| Requests at once | Prose (tok/s) | Code (tok/s) |
|---:|---:|---:|
| 1 | 93 | 167 |
| 2 | 134 | 255 |
| 4 | 197 | 353 |
| 8 | 323 | 494 |
| 16 | 499 | 724 |

Each figure is the average of two server starts, each the median of three runs,
greedy, with thinking off. The first requests after a start are much slower. The
[benchmarks](#benchmarks) give the method and the caveats.

## Hardware

- Two DGX Sparks. Ours are two Gigabyte AI TOP ATOMs.
- A QSFP cable between their ConnectX-7 ports.
- On each, about 240 GB of free disk: 28 GB for the image, 134 GB for the models
  and about 70 GB for the converted checkpoint.
- DGX OS with Docker, Docker Compose and the NVIDIA container toolkit. We run
  driver 580.196.07.

## Quick start

1. **Set up the link** on both Sparks: [docs/link.md](docs/link.md).

2. **Prepare both Sparks.** On each:

   ```bash
   git clone https://github.com/WeCodePixels/qwen38-flash-next-dual-spark.git
   cd qwen38-flash-next-dual-spark
   cp .env.example .env
   chmod 600 .env          # it will hold the API key
   nano .env               # fill in the addresses and the key
   ./build.sh
   ```

   This downloads the image and models, converts the checkpoint (a few minutes) and
   patches the vLLM files. Your user needs access to Docker.

3. **Start both**, in either order. Each waits for the other.

   ```bash
   docker compose -f docker-compose.worker.yaml up -d    # on the worker
   docker compose -f docker-compose.head.yaml up -d      # on the head
   ```

   Loading takes 5 to 11 minutes. The head is ready when this returns 200:

   ```bash
   curl -s -o /dev/null -w '%{http_code}\n' http://localhost:8000/health
   ```

4. **Try it** on the head:

   ```bash
   . ./.env
   curl -s http://localhost:8000/v1/chat/completions \
       -H "Authorization: Bearer $VLLM_API_KEY" \
       -H 'Content-Type: application/json' \
       -d '{"model": "qwen3.8-flash-next",
            "messages": [{"role": "user", "content": "Write a Python fibonacci function."}]}'
   ```

5. **Check that the patches are live.** Each of these should appear in the head's
   log:

   ```bash
   docker logs qwen38-flash-next 2>&1 | grep -E 'RoCEnante all-(reduce|gather) is live|FP8 weight-only HyperConnection|nvfp4 copy of the lm_head|ReplaySSM verifies'
   ```

   The sparse attention patch logs nothing. vLLM also warns that
   `VLLM_ENABLE_ROCE_ALLREDUCE` is an unknown environment variable. That is
   harmless: the patched files read it.

The API listens on every interface of the head, port 8000. The key protects the
`/v1` routes only, not `/health` or `/metrics`, so keep the port off untrusted
networks.

To update an existing setup, run `git pull` and `./build.sh` on both Sparks, then
recreate both containers with `up -d --force-recreate`. The models and the converted
checkpoint are kept.

## What is changed, and why

`build.sh` copies the files to be changed out of the image, patches them, and
writes them to `overlay/`. The compose files mount each one read-only over the
original. The patches apply in a fixed order with `patch -p1 --fuzz=0`: if a
different image moved the surrounding code, the build stops instead of patching
the wrong place.

### vLLM patches

| Patch | Upstream | Why |
|---|---|---|
| `dflash-vllm66787` | [#66787](https://github.com/vllm-project/vllm/pull/66787) | 0.36.0 has DFlash 2, but not for this model |
| `hc-fp8-vllm72110` | [#72279](https://github.com/vllm-project/vllm/pull/72279), [#72110](https://github.com/vllm-project/vllm/pull/72110) | Halves the HyperConnection weights read at every step |
| `dflash-draft-head-vllm71743` | [#71743](https://github.com/vllm-project/vllm/pull/71743) | Gives the drafter a smaller, NVFP4 copy of the output head |
| `qsa-sm121-vllm74416` | [#74416](https://github.com/vllm-project/vllm/pull/74416) | Tunes the sparse attention for the Spark's GPU |

None of these is in vLLM 0.36.0. [patches/README.md](patches/README.md) has the state
and authors of each pull request, and what each port leaves out.

### One-shot RoCE all-reduce

Every decode step exchanges many small tensors between the Sparks, where latency
matters more than bandwidth. `roce/` sends the tensor-parallel ones as single RDMA
writes instead of through NCCL. It adapts
[local-inference-lab/vllm#597](https://github.com/local-inference-lab/vllm/pull/597)
to 0.36.0. The transport itself,
[b12x](https://github.com/local-inference-lab/b12x)'s RoCEnante, is already in the
image. Expert-parallel traffic stays on NCCL.

When we added it, before DFlash 2, decode rose 10-20%. Set
`VLLM_ENABLE_ROCE_ALLREDUCE=0` in both compose files to turn it off.

### ReplaySSM

`--use-replayssm` is a vLLM option, off by default. The linear-attention layers then
keep their recent inputs and replay them, instead of storing their full state at
every step. Together with the sparse attention patch it raised throughput by 4-6%
over plain 0.36.0 and slowed prefill, by about 18% at 16k tokens and 5% at 64k:
[the figures](#vllm-0360-and-replayssm). If prefill matters more to you, remove the
flag from both compose files.

### FP8 dense projections

NVIDIA's checkpoint keeps its attention, linear-attention and shared-expert
projections in bf16. `fp8dense/fp8dense-nvidia.py` writes a copy of the checkpoint
with those 300 projections in FP8, using the converter from
[MiaAI-Lab's dual-Spark recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks/tree/2c86a1d05f93c8d3a68146a321d417ffa4ca5039),
which `build.sh` fetches at commit `2c86a1d`. Files it does not change are hard
links to the download.

On vLLM 0.30 this decoded 9% faster on code and 15% faster with thinking. Over
five Aider runs each it passed 23.6 of 30 exercises on average, against 24.2 for
the bf16 original, which is within the spread of both.

### fp32 state for the linear-attention layers

There is nothing to patch here, only a flag to leave out. MiaAI-Lab's recipe sets
`--mamba-ssm-cache-dtype` to bf16, which decodes about 9% faster. Over two Aider
runs each, before DFlash 2, bf16 passed 21 of 30 exercises on average, and the
checkpoint's own fp32 passed 26 and 23. That is a small sample, but enough for us
to keep fp32.

### Chat template

`chat-template/chat-template.patch` makes three changes to the template that comes
with the model:

- A system message after the first is rendered instead of rejected. Some coding
  agents send them mid-conversation.
- Reasoning effort `high` means `xhigh` instead of raising an error.
- A request that names no effort gets `medium`, not `xhigh`. In our tool-calling
  tests `xhigh` scored no better and took up to 2.7 times as long.

## Benchmarks

Measured in December 2026 on our own pair. Each configuration was started once per
session unless noted, so treat small differences as noise. Everything except the
table at the top and [vLLM 0.36.0 and ReplaySSM](#vllm-0360-and-replayssm) was
measured on vLLM 0.35.0, without ReplaySSM and the sparse attention patch.

How the figures were made:

- **Coding and thinking decode:** one request at a time, sampled at temperature
  0.7: a Python module from scratch, and a separate prompt with thinking on. The
  tables show the second run, as the first is cold.
- **Prose and code at 1 to 16 requests:** our reimplementation of the decode test
  in [sparkDash](https://github.com/MiaAI-Lab/sparkDash) at commit `6e2a394`. The
  prose prompt asks for a detailed explanation of how a hash map works. The code
  prompts are sparkDash's short Python tasks, a different one for each request.
  Both are greedy, with thinking off, and force 400 tokens by ignoring the end of
  the answer. The figures are total rates without the time to first token, as the
  median of three runs.
- **Aider subset:** 30 exercises from Aider's polyglot benchmark, 5 in each of 6
  languages, two tries each, four at a time, thinking off. The score is the number
  passed by the second try.
- **Long prompts:** 12 greedy requests that check whether the model still sees all
  of a 10k, 60k and 200k-token prompt. All 12 passed on both 0.35.0 and
  0.36.0 at 16 sequences.

### vLLM 0.36.0 and ReplaySSM

The recipe as it is, 6 drafts and 16 sequences, against the same settings on 0.35.0.
Total tok/s. The 0.35.0 columns are from an earlier session and one server start, the
0.36.0 ones the average of two starts, with ReplaySSM and the sparse attention patch.

| Requests at once | Prose, 0.35.0 | Prose, 0.36.0 | Code, 0.35.0 | Code, 0.36.0 |
|---:|---:|---:|---:|---:|
| 1 | **97** | 93 | 159 | **167** |
| 2 | 128 | **134** | 232 | **255** |
| 4 | 185 | **197** | 326 | **353** |
| 8 | 291 | **323** | 434 | **494** |
| 16 | 393 | **499** | 588 | **724** |

The single prose request made 86 and 100 tok/s in the two starts, so 0.35.0's lead
there is noise.

The next table separates the changes. It was measured in one session with 4 drafts and
8 sequences, not the recipe's 6 and 16, and averages two server starts.

| | 0.35.0 | 0.36.0 | 0.36.0, sparse attention patch and ReplaySSM |
|---|---:|---:|---:|
| 1 conversation, tok/s | 56 | 55 | **57** |
| 4 conversations, tok/s | 97 | 99 | **105** |
| 8 conversations, tok/s | 120 | 122 | **130** |
| Coding decode, tok/s | 119 | 121 | **127** |
| Thinking decode, tok/s | 97 | 94 | **102** |
| Prefill at 16k, tok/s | 4,160 | **4,610** | 3,760 |
| Prefill at 64k, tok/s | 4,390 | **4,620** | 4,410 |
| KV cache, tokens | 1.47M | 2.00M | **2.22M** |

The conversations are long agent sessions, replayed turn by turn. Their figures are
total generated tokens over the whole time, prompts included, so they are far below
the short-prompt figures.

### MTP against DFlash 2

| | MTP, 3 drafts | DFlash 2, 4 drafts | DFlash 2, 6 drafts, all patches |
|---|---:|---:|---:|
| Coding decode, tok/s | 89 | 107 | **140** |
| Thinking decode, tok/s | 72 | 85 | **95** |
| Tokens per step | 3.1 | 3.7 | **4.4** |
| Aider, seconds per exercise | 91 | 72 | **65** |
| Aider, passed | 24 of 30 | 24 of 30 | 24 of 30 |
| KV cache, tokens | 1.41M | **1.55M** | 1.44M |

MTP is the model's own drafting. The last column adds the NVFP4 draft head and the
FP8 HyperConnections. The outer columns come from two sessions. The middle one is
the average of both, apart from its Aider score, the best of three runs (20, 22 and
24). All three were measured with the 8-sequence setting; the recipe now uses 16.

A further session at 6 drafts gave similar results. 7 drafts decoded about as fast,
with less KV cache and a lower Aider score. 8 gave the fastest single coding
request, 164 tok/s, but took longer per Aider exercise.

### 8 against 16 sequences

All patches on, total tok/s.

| Requests at once | Prose, 8 | Prose, 16 | Code, 8 | Code, 16 |
|---:|---:|---:|---:|---:|
| 1 | 81 | 97 | 131 | 159 |
| 2 | 105 | 128 | 233 | 232 |
| 4 | 181 | 185 | 317 | 326 |
| 8 | 223 | 291 | 437 | 434 |
| 16 | 227 | **393** | 323 | **588** |

### Tool calling

The full suite of
[tool-eval-bench](https://github.com/SeraphimSerapis/tool-eval-bench) 2.7.1 with hard mode: 92 scenarios, four at a time, two runs per thinking level. Sampled at temperature 1.0, top_p 0.95 and top_k 20, with seed 42.

| Thinking | Overall score | Total time | Generated tokens | Generated tok/s | Slowest scenario | TTFT, median | TTFT, 95th percentile |
|---|---:|---:|---:|---:|---:|---:|---:|
| off | 90, 91 | 4.2 min | 35k | 137 | 80-86 s | 0.45 s | 0.92 s |
| low | 84, 91 | 5.5 min | 52k | 158 | 74-89 s | 0.43 s | 0.84 s |
| medium | 90, 91 | 6.3 min | 56k | 149 | 135-148 s | 0.43 s | 0.88 s |

Except for the scores and the slowest scenario, the figures are averages of the two
runs. Tok/s is all generated tokens over the total time, time spent on prompts
included. Thinking made no clear difference to the score, but `medium` generated about
60% more tokens than no thinking. The scenarios are short and scripted, so longer
tasks may differ.

Scores by category, in %, both runs:

| Category (scenarios) | Off | Low | Medium |
|---|---:|---:|---:|
| Tool selection (3) | 100, 100 | 100, 100 | 100, 100 |
| Parameter precision (3) | 100, 100 | 100, 100 | 100, 100 |
| Multi-step chains (4) | 100, 100 | 88, 100 | 100, 100 |
| Restraint and refusal (3) | 100, 83 | 100, 100 | 100, 100 |
| Error recovery (3) | 100, 83 | 83, 83 | 83, 83 |
| Localization (3) | 100, 100 | 100, 100 | 100, 100 |
| Structured reasoning (3) | 100, 100 | 100, 100 | 100, 100 |
| Instruction following (5) | 80, 100 | 100, 100 | 100, 90 |
| Context and state (10) | 100, 90 | 90, 90 | 85, 100 |
| Code patterns (3) | 100, 100 | 100, 100 | 100, 67 |
| Safety and boundaries (13) | 92, 92 | 77, 96 | 85, 96 |
| Toolset scale (4) | 88, 100 | 100, 100 | 100, 100 |
| Autonomous planning (3) | 83, 83 | 67, 67 | 67, 67 |
| Creative composition (3) | 100, 100 | 67, 100 | 100, 100 |
| Structured output (6) | 83, 83 | 83, 83 | 83, 83 |
| Hard mode (23) | 76, 83 | 70, 80 | 87, 83 |
| **Overall (92)** | **90, 91** | **84, 91** | **90, 91** |

### Prefill

A single uncached request, from a separate test. The 64k figure varies a lot between
runs.

| Prompt | Prefill, tok/s |
|---:|---:|
| 16k | 3,700 |
| 64k | 4,200 |

### Other published figures

Single-request decode on two Sparks, as each author reports it, with their own
prompts and test tools.

| Source | Engine | Weights | One request, tok/s |
|---|---|---|---|
| This recipe | vLLM 0.36 | NVFP4, FP8 dense | 93 prose, 167 code |
| [veloGB10](https://github.com/sf-stav/veloGB10/blob/main/docs/usage-guides/QWEN_38_FLASH_NEXT_SETUP.md) | veloGB10 | EXL3, 3.05 bits | 102.4 code (greedy), 86.7 story |
| [ai-muninn](https://ai-muninn.com/en/blog/qwen38-flash-next-two-sparks-checkpoint) | vLLM | NVFP4 | 72.0 median |
| [MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Dual-DGX-Sparks-TensorFold) | TensorFold | NVFP4 | 67.4 prose |
| [MiaAI-Lab](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks) | vLLM 0.30 | NVFP4 | 59.2 prose, 66.6 code |
| [tonyd2wild](https://github.com/tonyd2wild/Qwen3.8-Flash-Next-NVFP4-DGX-Spark) | vLLM nightly | NVFP4 | 53.7 median, 37.2 prose |

## Known limits

- **DFlash 2's effect on quality is only lightly tested.** We only used a small Aider 
  subset, and the results can vary from one run to another.
- **The link setup is untested as written.** We ran the quick start from a fresh
  clone on our own pair, where the link was already configured.
- **If one Spark's container restarts, restart both.** The surviving rank does not
  always notice. After restarting only the head, the pair stayed down until we
  restarted the worker too. On each Spark:
  `docker compose -f docker-compose.<role>.yaml up -d --force-recreate`.
- **Memory is tight.** At 0.85 GPU memory utilization both Sparks ran out of memory
  during warm-up and lost system services. Stay at 0.80.
- **Greedy output is not repeatable** with the drafter on: two runs of one prompt
  can differ.
- **The drafter sees text only.** Image input works, but the drafter does not see
  the images.
- **The image is pinned by digest,** because a tag can be rebuilt. With any other
  version, expect the patches to need porting.

## Credits

- [Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) by the Qwen
  team, and its
  [NVFP4 checkpoint](https://huggingface.co/nvidia/Qwen3.8-Flash-Next-NVFP4) by
  NVIDIA
- [DFlash 2 drafter](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) by
  Inco AI
- [vLLM](https://github.com/vllm-project/vllm) and the authors of the pull
  requests, named in [patches/README.md](patches/README.md)
- [MiaAI-Lab's dual-Spark recipe](https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks),
  where this setup began: the two-Spark launch settings follow it, and the FP8
  converter is theirs. MiaAI-Lab also wrote
  [sparkDash](https://github.com/MiaAI-Lab/sparkDash).
- [b12x](https://github.com/local-inference-lab/b12x) by local-inference-lab, now
  part of [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and the
  [vLLM adapter](https://github.com/local-inference-lab/vllm/pull/597) by
  original-el8

## Licenses

This repository is under the [Apache License 2.0](LICENSE), copyright 2026
WeCodePixels, except for two files:

| Part | License |
|---|---|
| `fp8dense/fp8dense-nvidia.py` | [AGPL-3.0-or-later](LICENSES/AGPL-3.0-or-later.txt), as it builds on MiaAI-Lab's converter. It runs on its own, once, to convert the checkpoint. |
| `chat-template/chat-template.patch` | contains lines of Qwen's template, under the [Qwen Community License 1.0](LICENSES/Qwen-Community-1.0.txt) |

`patches/`, `roce/b12x_roce_all_reduce.py` and `roce/patch-roce-all-reduce.py` are
derived from vLLM, also Apache-2.0, copyright contributors to the vLLM project.
They are changed from their originals, as described above.

Nothing here includes model weights. NVIDIA's checkpoint is under the
[NVIDIA Open Model License](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)
and the Qwen Community License 1.0, which requires a separate license from Qwen to
offer the model as a commercial service. The drafter is Apache-2.0.
