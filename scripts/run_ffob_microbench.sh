#!/usr/bin/env bash
# FF-OPBENCH-v2 runner.  NOT EXECUTED by the preparation phase.  Launches MP-SPDZ compilation and three local Rep3 parties
# on SYNTHETIC programs only.  Refuses to run unless the repository owner has authorised it explicitly:
#     FFOB_AUTHORIZED=yes FFOB_TS=<new timestamp> scripts/run_ffob_microbench.sh [group ...]
# Output goes to a NEW directory results/codesign/opbench_v2_seed42_<FFOB_TS>/ ; an existing directory is never reused.
set -euo pipefail
[ "${FFOB_AUTHORIZED:-}" = "yes" ] || { echo "refusing: set FFOB_AUTHORIZED=yes after explicit approval" >&2; exit 2; }
[ -n "${FFOB_TS:-}" ] || { echo "refusing: set FFOB_TS to a new timestamp" >&2; exit 2; }
REPS="${FFOB_REPS:-3}"
REPO="$(cd "$(dirname "$0")/.." && pwd)"
export MP_SPDZ_ROOT="${MP_SPDZ_ROOT:-$HOME/MP-SPDZ}"
OUT="$REPO/results/codesign/opbench_v2_seed42_${FFOB_TS}"
[ ! -e "$OUT" ] || { echo "refusing: $OUT exists" >&2; exit 2; }
SRC="$REPO/mpc/programs/ff/opbench_v2"
python3 "$REPO/scripts/build_ff_opbench_v2.py" --check || { echo "generated programs are stale" >&2; exit 2; }
mkdir -p "$OUT/logs" "$OUT/compile"
(cd "$MP_SPDZ_ROOT" && git rev-parse HEAD) > "$OUT/mpspdz_commit.txt"
sha256sum "$SRC"/* > "$OUT/source_sha256.txt"
if [ "$#" -gt 0 ]; then GROUPS_TO_RUN=("$@"); else
  GROUPS_TO_RUN=($(cd "$SRC" && ls ffob_*.mpc | sed 's/^ffob_//; s/\.mpc$//' | grep -v '^selftest$')); fi
cd "$MP_SPDZ_ROOT"
run_one() {   # $1 = program name incl. mode suffix, $2 = log name
  for rep in $(seq 1 "$REPS"); do
    env -u DEBUG Scripts/ring.sh "$1" > "$OUT/logs/$2.rep$rep.log" 2>&1
  done
}
# 1. correctness self-test (public synthetic constants)
cp "$SRC/ffob_selftest.mpc" Programs/Source/
{ /usr/bin/time -f "compile_wall_s=%e" env -u DEBUG python3 compile.py -M -E ring ffob_selftest ; } > "$OUT/compile/selftest.log" 2>&1
env -u DEBUG Scripts/ring.sh ffob_selftest > "$OUT/logs/selftest.rep1.log" 2>&1
# 2. isolated groups, op and null modes
for g in "${GROUPS_TO_RUN[@]}"; do
  cp "$SRC/ffob_$g.mpc" Programs/Source/
  for mode in op null; do
    { /usr/bin/time -f "compile_wall_s=%e" env -u DEBUG python3 compile.py -M -E ring "ffob_$g" "$mode" ; } > "$OUT/compile/${g}_$mode.log" 2>&1
    run_one "ffob_$g-$mode" "${g}_$mode"
  done
done
python3 "$REPO/scripts/ffob_parse_log.py" "$SRC/ffob_selftest_expected.json" "$OUT"/logs/*.log > "$OUT/parsed_summary.jsonl"
echo "done: $OUT"
