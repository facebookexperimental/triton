#!/bin/bash
# Staged TLX vs asm run: build the asm code object -> smoke (guard bands) -> parity -> timing (interleaved rounds).
# Usage: [PY=python3] [ROUNDS=3] [OUT=dir] ./run.sh [build] [smoke] [parity] [time]   (no stage: all four)
# PY: a Python with a ROCm build of PyTorch and this Triton fork (TLX); the asm side needs only torch.
set -u
D=$(cd "$(dirname "$0")" && pwd); O=${OUT:-$D/out}; mkdir -p "$O"
PY=${PY:-python3}; ROUNDS=${ROUNDS:-3}
STAGES=${*:-build smoke parity time}
step() {  # TAG OUTFILE SIDE ARGS...: stop on failure; never pipe a GPU run through tail
  local tag=$1 out=$2; shift 2; echo "=== $tag $(date +%T)"
  $PY -u "$D/bench.py" "$@" > "$out" 2>&1 < /dev/null; local rc=$?
  grep -E '^\[(tlx|asm)' "$out" | cut -c1-240
  [ $rc -eq 0 ] || { echo "=== failed: $tag (rc=$rc), see $out"; exit 1; }
}
for s in $STAGES; do case $s in
build)
  bash "$D/asm_vendor/build_asm.sh" || exit 1 ;;
smoke)  # one shape per process, 2 MiB guard bands around every buffer
  for side in asm tlx; do for sh in fresh_2x8k 4k_on_124k; do
    REPRO_SMOKE=1 REPRO_GUARD=2097152 step "smoke $side $sh" "$O/smoke_${side}_$sh.out" $side 1 $sh
  done; done ;;
parity)
  rm -rf "$O/par"
  for side in asm tlx; do REPRO_SMOKE=1 REPRO_SAVE=$O/par step "parity $side" "$O/par_$side.out" $side 1; done
  echo "=== parity check"; $PY "$D/parity_check.py" "$O/par" || { echo "=== parity FAILED"; exit 1; } ;;
time)  # rounds alternate which side goes first: one round cannot resolve a few-percent gap
  rm -f "$O"/time_*.out
  for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) = 1 ]; then L="tlx asm"; else L="asm tlx"; fi
    for side in $L; do
      step "time $side warm r$r" "$O/time_${side}_warm_r$r.out" $side 20
      REPRO_FLUSH_MB=1024 step "time $side flushed r$r" "$O/time_${side}_flushed_r$r.out" $side 20
    done
  done
  (cd "$D" && $PY table.py "$O"/time_*_r*.out) | tee "$O/table.md" ;;
*) echo "unknown stage $s"; exit 2 ;;
esac; done
echo "=== done $(date +%T)"
