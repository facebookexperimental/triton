#!/bin/bash
# Staged TLX vs FlyDSL run: smoke (guard bands) -> parity (bitwise) -> timing (interleaved rounds).
# Usage: [TLX_PY=...] [FLY_PY=...] [ROUNDS=3] [OUT=dir] ./run.sh [smoke] [parity] [time]   (no stage: all three)
# TLX_PY / FLY_PY: the Python of the TLX environment (Triton with TLX) and of the FlyDSL environment (flydsl 0.5.0);
# both default to python3. Each bench gets its REPRO_* settings through the environment.
set -u
D=$(cd "$(dirname "$0")" && pwd); O=${OUT:-$D/out}; mkdir -p "$O"
TLX_PY=${TLX_PY:-python3}; FLY_PY=${FLY_PY:-python3}; ROUNDS=${ROUNDS:-3}
STAGES=${*:-smoke parity time}
py() { local side=$1; shift; if [ "$side" = tlx ]; then $TLX_PY -u "$D/bench_tlx.py" "$@"; else $FLY_PY -u "$D/bench_fly.py" "$@"; fi; }
step() {  # TAG OUTFILE SIDE ARGS...: stop on failure; never pipe a GPU run through tail
  local tag=$1 out=$2; shift 2; echo "=== $tag $(date +%T)"
  py "$@" > "$out" 2>&1 < /dev/null; local rc=$?
  grep -E '^\[(tlx|fly)' "$out" | cut -c1-220
  [ $rc -eq 0 ] || { echo "=== failed: $tag (rc=$rc), see $out"; exit 1; }
}
for s in $STAGES; do case $s in
smoke)  # one shape per process, 2 MiB guard bands around every buffer
  for side in tlx fly; do for sh in 1024:uniform 8192:uniform 16384:zipf1.2-hot; do
    REPRO_SMOKE=1 REPRO_GUARD=2097152 step "smoke $side $sh" "$O/smoke_${side}_${sh/:/_}.out" $side 1 $sh
  done; done ;;
parity)
  rm -rf "$O/par"
  for side in tlx fly; do
    REPRO_SAVE=$O/par step "parity $side" "$O/par_$side.out" $side 3 1024:uniform 8192:zipf0.8-hot 16384:uniform
  done
  echo "=== parity check"; $FLY_PY "$D/parity_check.py" "$O/par" || { echo "=== parity FAILED"; exit 1; } ;;
time)  # rounds alternate which library goes first: one round cannot resolve a 1-3% gap
  rm -f "$O"/time_*.out
  COLD="8192:uniform 8192:zipf0.8-hot 16384:uniform 16384:zipf0.8-hot"
  for r in $(seq 1 "$ROUNDS"); do
    if [ $((r % 2)) = 1 ]; then L="tlx fly"; else L="fly tlx"; fi
    for side in $L; do
      step "time $side hot r$r" "$O/time_${side}_hot_r$r.out" $side 20
      REPRO_FLUSH_MB=1024 step "time $side cold r$r" "$O/time_${side}_cold_r$r.out" $side 20 $COLD
    done
  done
  $FLY_PY "$D/table.py" "$O"/time_*_r*.out | tee "$O/table.md" ;;
*) echo "unknown stage $s"; exit 2 ;;
esac; done
echo "=== done $(date +%T)"
