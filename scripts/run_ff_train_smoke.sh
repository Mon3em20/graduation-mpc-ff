#!/usr/bin/env bash
# Compile and run one mode of mpc/programs/ff/ff_train_smoke.mpc under MP-SPDZ Rep3 Ring,
# measuring compile time and per-party peak RSS.
#
# Usage: run_ff_train_smoke.sh <input-dir> <out-dir> <program-args...>
#   e.g. run_ff_train_smoke.sh in/ out/ sampler det 429  |  ... embed prod 90  |  ... train diag L12 128 fixed
# Compile : python3 compile.py -M -E ring ff_train_smoke <args>
#           (the compile half of the project's `compile-run.py -M -E ring` workflow)
# Run     : Scripts/ring.sh <schedule> -IF <input-dir>/Input
#           (the run half of compile-run.py: it execs exactly this script)
# Inputs are read via -IF; Player-Data/Input-P*-0 is neither read nor written.
set -euo pipefail

if [[ $# -lt 3 ]]; then
    echo "Usage: $0 <input-dir> <out-dir> <program-args...>" >&2; exit 2
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MP_SPDZ_ROOT="${MP_SPDZ_ROOT:-}"
MP_SPDZ_PYTHON="${MP_SPDZ_PYTHON:-python3}"
INPUT_DIR="$(cd "$1" && pwd)"
OUT_DIR="$2"
shift 2
PROGRAM_ARGS=("$@")
SOURCE="$REPO_ROOT/mpc/programs/ff/ff_train_smoke.mpc"

[[ -n "$MP_SPDZ_ROOT" && -x "$MP_SPDZ_ROOT/Scripts/ring.sh" && -f "$MP_SPDZ_ROOT/compile.py" ]] || {
    echo "MP_SPDZ_ROOT must point to an MP-SPDZ installation" >&2; exit 1; }
for p in 0 1 2; do [[ -f "$INPUT_DIR/Input-P$p-0" ]] || { echo "missing $INPUT_DIR/Input-P$p-0" >&2; exit 1; }; done
[[ ! -e "$OUT_DIR" ]] || { echo "refusing to reuse existing output directory: $OUT_DIR" >&2; exit 1; }
mkdir -p "$OUT_DIR"; OUT_DIR="$(cd "$OUT_DIR" && pwd)"

TARGET="$MP_SPDZ_ROOT/Programs/Source/ff_train_smoke.mpc"
cp -- "$SOURCE" "$TARGET.$$.tmp" && cmp -- "$SOURCE" "$TARGET.$$.tmp" && mv -f -- "$TARGET.$$.tmp" "$TARGET"

SCHEDULE="ff_train_smoke-$(IFS=-; echo "${PROGRAM_ARGS[*]}")"
COMPILE_CMD=("$MP_SPDZ_PYTHON" compile.py -M -E ring ff_train_smoke "${PROGRAM_ARGS[@]}")
RUN_CMD=(Scripts/ring.sh "$SCHEDULE" -IF "$INPUT_DIR/Input")
{
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "cwd: $MP_SPDZ_ROOT"
    echo "compile_command: env -u DEBUG ${COMPILE_CMD[*]}"
    echo "run_command: env -u DEBUG prefix='/usr/bin/time -f %M -a -o rss_kb.txt' ${RUN_CMD[*]}"
    echo "source: $SOURCE"
    echo "schedule: $SCHEDULE"
} > "$OUT_DIR/command.txt"

CSTATUS=0
( cd "$MP_SPDZ_ROOT" && env -u DEBUG /usr/bin/time -f "compile_wall_seconds=%e compile_peak_rss_kb=%M" \
    -o "$OUT_DIR/compile_time.txt" "${COMPILE_CMD[@]}" ) > "$OUT_DIR/compile_stdout.log" 2> "$OUT_DIR/compile_stderr.log" || CSTATUS=$?
echo "compile_exit_status: $CSTATUS" >> "$OUT_DIR/command.txt"
[[ $CSTATUS -eq 0 ]] || { echo "compile failed ($CSTATUS); see $OUT_DIR" >&2; exit "$CSTATUS"; }

rm -f "$MP_SPDZ_ROOT"/logs/"$SCHEDULE"-[0-2] "$OUT_DIR/rss_kb.txt"
RSTATUS=0
( cd "$MP_SPDZ_ROOT" && env -u DEBUG prefix="/usr/bin/time -f %M -a -o $OUT_DIR/rss_kb.txt" \
    /usr/bin/time -f "run_wall_seconds=%e" -o "$OUT_DIR/run_time.txt" "${RUN_CMD[@]}" ) \
    > "$OUT_DIR/run_stdout.log" 2> "$OUT_DIR/run_stderr.log" || RSTATUS=$?
for p in 0 1 2; do
    cp -- "$MP_SPDZ_ROOT/logs/$SCHEDULE-$p" "$OUT_DIR/party$p.log" 2>/dev/null || true
done
echo "run_exit_status: $RSTATUS" >> "$OUT_DIR/command.txt"
echo "exit status compile=$CSTATUS run=$RSTATUS; artifacts in $OUT_DIR"
exit "$RSTATUS"
