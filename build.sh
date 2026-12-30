#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Prepares one Spark: downloads the models, builds the FP8-dense checkpoint,
# patches the image's own vLLM files and the model's chat template. Run it on
# both Sparks. Safe to run again: downloads resume, a finished checkpoint is
# kept, and the two patch steps always start from the originals.
#
# Usage: ./build.sh [download] [fp8dense] [overlay] [template]
#        With no argument, all four in that order.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

MODEL=nvidia/Qwen3.8-Flash-Next-NVFP4
MODEL_REV=fc694b54fb0174e0913e6adf86691ef85a4ead47
DRAFTER=incoai/Qwen3.8-Flash-Next-DFlash2
DRAFTER_REV=a22a1744e85c17364dcc54a6a420af7135d4c7f6
MIAAI_REPO=https://github.com/MiaAI-Lab/Qwen3.8-Flash-Next-Dual-DGX-Sparks
MIAAI_COMMIT=2c86a1d05f93c8d3a68146a321d417ffa4ca5039

# Where the image installs vLLM; the compose files mount over the same path.
PACKAGE=/usr/local/lib/python3.14/dist-packages/vllm
# In this order: each applies to what the ones before it left.
PATCHES=(
    dflash-vllm66787.patch
    hc-fp8-vllm72110.patch
    dflash-draft-head-vllm71743.patch
    qsa-sm121-vllm74416.patch
)
ROCE_FILES=(
    distributed/device_communicators/cuda_communicator.py
    distributed/parallel_state.py
    v1/worker/gpu_worker.py
)

# Read from the compose file, so the image patched is the one that runs.
IMAGE=$(sed -n 's/^ *image: //p' docker-compose.head.yaml)

SNAPSHOT=hub/models--${MODEL/\//--}/snapshots/$MODEL_REV
FP8_SNAPSHOT=hub/models--local--Qwen3.8-Flash-Next-NVFP4-FP8dense/snapshots/${MODEL_REV:0:8}-fp8dense

step() { printf '\n== %s\n' "$*"; }
die() { echo "build.sh: $*" >&2; exit 1; }

hf_download() {
    docker run --rm -v "$PWD/huggingface:/hf" -e HF_HOME=/hf \
        --entrypoint hf "$IMAGE" download "$1" --revision "$2"
}

download() {
    step "Image and models (~135 GB to download beyond the image)"
    docker pull "$IMAGE"
    mkdir -p huggingface
    hf_download "$MODEL" "$MODEL_REV"
    hf_download "$DRAFTER" "$DRAFTER_REV"
}

# config.json is written last, so a build cut short runs again and keeps the
# shards it finished. CPU only.
fp8dense() {
    step "FP8-dense checkpoint (a few minutes, ~70 GB more)"
    if [ -e "huggingface/$FP8_SNAPSHOT/config.json" ]; then
        echo "already built"
        return
    fi
    [ -d miaai/.git ] || git clone --quiet "$MIAAI_REPO" miaai
    git -C miaai -c advice.detachedHead=false checkout --quiet "$MIAAI_COMMIT"
    docker run --rm -e CUDA_VISIBLE_DEVICES= --entrypoint python3 \
        -v "$PWD/huggingface:/hf" \
        -v "$PWD/miaai/files/fp8dense:/work:ro" \
        -v "$PWD/fp8dense/fp8dense-nvidia.py:/fp8dense-nvidia.py:ro" \
        "$IMAGE" /fp8dense-nvidia.py --src "/hf/$SNAPSHOT" --dst "/hf/$FP8_SNAPSHOT"
}

# No fuzz: if the surrounding code moved, stop instead of patching the wrong
# place.
overlay() {
    step "vLLM overlay"
    local tmp container f p
    local -a files
    mapfile -t files < <(sed -n 's|^+++ b/vllm/||p' "${PATCHES[@]/#/patches/}" | sort -u)
    tmp=$(mktemp -d)
    container=$(docker create "$IMAGE" /bin/true)
    trap "docker rm '$container' >/dev/null; rm -rf '$tmp' overlay.part" EXIT
    mkdir "$tmp/roce"
    for f in "${files[@]}"; do
        mkdir -p "$tmp/vllm/$(dirname "$f")"
        docker cp -q "$container:$PACKAGE/$f" "$tmp/vllm/$f"
    done
    for f in "${ROCE_FILES[@]}"; do
        docker cp -q "$container:$PACKAGE/$f" "$tmp/roce/"
    done
    for p in "${PATCHES[@]}"; do
        patch -p1 -d "$tmp" --batch --fuzz=0 --no-backup-if-mismatch <"patches/$p"
    done
    python3 roce/patch-roce-all-reduce.py "$tmp/roce" "$tmp/roce-patched"

    rm -rf overlay.part
    for f in "${files[@]}"; do
        install -D -m 644 "$tmp/vllm/$f" "overlay.part/$f"
    done
    for f in "${ROCE_FILES[@]}"; do
        install -D -m 644 "$tmp/roce-patched/$(basename "$f")" "overlay.part/$f"
    done

    # A patched file nobody mounts would run unpatched, without a word.
    for f in "${files[@]}" "${ROCE_FILES[@]}"; do
        for c in docker-compose.head.yaml docker-compose.worker.yaml; do
            grep -qF -- "- ./overlay/$f:$PACKAGE/$f:ro" "$c" || die "$c does not mount overlay/$f"
        done
    done
    rm -rf overlay
    mv overlay.part overlay
    echo "overlay/: $((${#files[@]} + ${#ROCE_FILES[@]})) files"
}

template() {
    step "Chat template"
    install -m 644 "huggingface/$SNAPSHOT/chat_template.jinja" chat-template.jinja
    patch --batch --fuzz=0 --no-backup-if-mismatch chat-template.jinja chat-template/chat-template.patch
}

[ $# -gt 0 ] || set -- download fp8dense overlay template
for s in "$@"; do
    case $s in
        download | fp8dense | overlay | template) ;;
        *) die "unknown step: $s" ;;
    esac
done
for s in "$@"; do "$s"; done
