#!/usr/bin/env bash
# usage: TRUNC_AUTHORIZED=yes run_trunc_stress.sh <default|rn> <N> <out_dir>   (synthetic data only)
set -euo pipefail
[ "${TRUNC_AUTHORIZED:-}" = yes ] || { echo "set TRUNC_AUTHORIZED=yes"; exit 2; }
V=$1; N=$2; OUT=$(realpath -m "$3"); [ ! -e "$OUT" ] || { echo "exists"; exit 2; }
ROOT=$(cd "$(dirname "$0")/../.." && pwd); MP=${MP_SPDZ_ROOT:-$HOME/MP-SPDZ}
ARGS="$N"; NAME=trunc_stress-$N; [ "$V" = rn ] && { ARGS="$N rn"; NAME=trunc_stress-$N-rn; }
mkdir -p "$OUT"; cp "$ROOT/mpc/programs/validation/trunc_stress.mpc" "$MP/Programs/Source/trunc_stress.mpc"
{ echo "variant=$V N=$N date=$(date -u +%FT%TZ) mp_spdz_commit=$(git -C $MP rev-parse HEAD)"; sha256sum "$ROOT/mpc/programs/validation/trunc_stress.mpc" "$ROOT/mpc/programs/ff/ff_matched.mpc";
  echo "compile: env -u DEBUG python3 compile.py -M -E ring trunc_stress $ARGS"; echo "run: env -u DEBUG Scripts/ring.sh $NAME"; } > "$OUT/command.txt"
cd "$MP"
/usr/bin/time -f "%e s %M KB" -o "$OUT/compile_time.txt" env -u DEBUG python3 compile.py -M -E ring trunc_stress $ARGS > "$OUT/compile_stdout.log" 2> "$OUT/compile_stderr.log"
/usr/bin/time -f "%e s %M KB" -o "$OUT/run_time.txt" env -u DEBUG Scripts/ring.sh $NAME > "$OUT/run_stdout.log" 2> "$OUT/run_stderr.log"
echo "exit ok" >> "$OUT/command.txt"
