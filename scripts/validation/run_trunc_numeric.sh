#!/usr/bin/env bash
# TRUNC-INV: compile + run the synthetic numerical-accuracy program (small, no dataset, no Player-Data) for one variant.
# usage: TRUNC_AUTHORIZED=yes run_trunc_numeric.sh <default|rn> <out_dir (must not exist)>
set -euo pipefail
[ "${TRUNC_AUTHORIZED:-}" = yes ] || { echo "refusing: set TRUNC_AUTHORIZED=yes"; exit 2; }
V=$1; OUT=$(realpath -m "$2"); [ ! -e "$OUT" ] || { echo "refusing: $OUT exists"; exit 2; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd); MP=${MP_SPDZ_ROOT:-$HOME/MP-SPDZ}
ARGS=""; NAME=trunc_numeric; [ "$V" = rn ] && { ARGS=rn; NAME=trunc_numeric-rn; }
mkdir -p "$OUT"; cp "$ROOT/mpc/programs/validation/trunc_numeric.mpc" "$MP/Programs/Source/trunc_numeric.mpc"
{ echo "variant=$V"; echo "date=$(date -u +%FT%TZ)"; echo "mp_spdz_commit=$(git -C $MP rev-parse HEAD)";
  sha256sum "$ROOT/mpc/programs/validation/trunc_numeric.mpc" "$ROOT/scripts/validation/trunc_vectors.py" "$ROOT/mpc/programs/ff/ff_matched.mpc";
  echo "compile: env -u DEBUG python3 compile.py -M -E ring trunc_numeric $ARGS"; echo "run: env -u DEBUG Scripts/ring.sh $NAME"; } > "$OUT/command.txt"
cd "$MP"
/usr/bin/time -f "%e s %M KB" -o "$OUT/compile_time.txt" env -u DEBUG python3 compile.py -M -E ring trunc_numeric $ARGS > "$OUT/compile_stdout.log" 2> "$OUT/compile_stderr.log"
/usr/bin/time -f "%e s %M KB" -o "$OUT/run_time.txt" env -u DEBUG Scripts/ring.sh $NAME > "$OUT/run_stdout.log" 2> "$OUT/run_stderr.log"
echo "exit ok" >> "$OUT/command.txt"
