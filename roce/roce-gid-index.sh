#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# Prints the GID index of the RoCE v2 IPv4 entry that every HCA in
# NCCL_IB_HCA (or the arguments) shares. Exits 1 when they have none in
# common. docs/link.md says why it is not pinned.
set -euo pipefail

hcas=("$@")
[ ${#hcas[@]} -gt 0 ] || IFS=, read -ra hcas <<<"${NCCL_IB_HCA:?}"

common=
first=1
for hca in "${hcas[@]}"; do
    port=/sys/class/infiniband/${hca%%:*}/ports/1
    found=
    for type in "$port"/gid_attrs/types/*; do
        i=${type##*/}
        [ "$(cat "$type" 2>/dev/null)" = "RoCE v2" ] || continue
        case $(cat "$port/gids/$i") in
            0000:0000:0000:0000:0000:ffff:*) found+=" $i" ;;
        esac
    done
    if [ -n "$first" ]; then
        common=$found
        first=
    else
        common=$(comm -12 <(tr ' ' '\n' <<<"$common" | sort) <(tr ' ' '\n' <<<"$found" | sort) | tr '\n' ' ')
    fi
done
index=$(tr ' ' '\n' <<<"$common" | sort -n | grep -m1 . || true)
[ -n "$index" ] || { echo "no RoCE v2 IPv4 GID common to ${hcas[*]}" >&2; exit 1; }
echo "$index"
