#!/usr/bin/env bash
# PARITY-v2 batch 2 (owner's manual step; prepared 2026-12-07, NOT run by the assistant).
#   A) depth control, seed 42: BP-v2 one hidden layer at lr 0.05 and lr 0.1 (lr chosen by the same rule)
#   B) timing repeats, seed 42: 3 x the 4 core programs
#   C) seeds 43-46: the 4 core programs
# Core programs: BP-v2 lr0.3 (2 hidden) | BP-v2 lr0.1_h1 (1 hidden) | FF-v2 B | FF-v2 B_C1_C2_C3
# Estimated total: about 35-45 minutes on this host.  Every run goes to a NEW directory (runner refuses reuse).
# Usage:  cd ~/graduation-mpc-ff && V2_CONFIRM_RUN=yes V2_CONFIRM_FULL=yes bash scripts/run_v2_batch2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${V2_CONFIRM_RUN:?set V2_CONFIRM_RUN=yes}" "${V2_CONFIRM_FULL:?set V2_CONFIRM_FULL=yes}"
export MP_SPDZ_ROOT="${MP_SPDZ_ROOT:-$HOME/MP-SPDZ}" V2_CONFIRM_RUN V2_CONFIRM_FULL

TS=$(date +%Y%m%d_%H%M%S)
B=results/mpc/v2/bundles
FF42=results/mpc/ff/matched/SECURE-FF-MATCHED-v1/seed42
OUT=results/mpc/v2/full
LOG="$OUT/batch2_${TS}.log"
mkdir -p "$OUT"
exec > >(tee -a "$LOG") 2>&1
echo "PARITY-v2 batch 2 start $TS"

ffb()  { [[ "$1" == 42 ]] && echo "$FF42" || echo "$B/ff_seed$1_full"; }
run()  { scripts/run_v2.sh run "$@"; }   # run <prog> full <arg> <bundle> <out>

core() {   # core <seed> <tag>
    local s="$1" tag="$2"
    run bp_v2 full lr0.3    "$B/bp_seed${s}_full"    "$OUT/bp_lr0.3_s${s}_${tag}_$TS"
    run bp_v2 full lr0.1_h1 "$B/bp_h1_seed${s}_full" "$OUT/bp_lr0.1_h1_s${s}_${tag}_$TS"
    run ff_v2 full B          "$(ffb "$s")"           "$OUT/ff_B_s${s}_${tag}_$TS"
    run ff_v2 full B_C1_C2_C3 "$(ffb "$s")"           "$OUT/ff_B_C1_C2_C3_s${s}_${tag}_$TS"
}

# A) depth control, seed 42 (lr0.1_h1 seed 42 is also repeat 1 of the core set below)
run bp_v2 full lr0.05_h1 "$B/bp_h1_seed42_full" "$OUT/bp_lr0.05_h1_s42_r1_$TS"
# B) seed 42, 3 repeats of the core set
for r in r1 r2 r3; do core 42 "$r"; done
# C) seeds 43-46
for s in 43 44 45 46; do core "$s" r1; done

echo "PARITY-v2 batch 2 done: $TS   log: $LOG"
