#!/bin/bash
# Generate and assemble the hand-scheduled asm kernel: gen_fa5.py with build_opts.txt -> fa5_full.s -> fa5_full.co.
# Needs python3 and ROCm's LLVM (amdclang++, ld.lld; ROCM_PATH defaults to /opt/rocm). The code object must match the
# measured build byte for byte (sha256 below); the bench refuses any other.
set -eu
D=$(cd "$(dirname "$0")" && pwd)
B=${ROCM_PATH:-/opt/rocm}/lib/llvm/bin
SHA=6c4b8d30f12f6bf89c5f21f88ccb0bfa8d5c91f20fb4aa43c30660e3f9392129
# shellcheck disable=SC2046
python3 "$D/gen_fa5.py" "$D/fa5_full.s" $(cat "$D/build_opts.txt")
"$B/amdclang++" -x assembler -target amdgcn-amd-amdhsa -mcpu=gfx1250 -c "$D/fa5_full.s" -o "$D/fa5_full.o"
"$B/ld.lld" -shared "$D/fa5_full.o" -o "$D/fa5_full.co"
got=$(sha256sum "$D/fa5_full.co" | cut -d' ' -f1)
[ "$got" = "$SHA" ] || { echo "fa5_full.co sha256 $got, expected $SHA (different generator or assembler?)"; exit 1; }
echo "built $D/fa5_full.co (sha256 $SHA)"
