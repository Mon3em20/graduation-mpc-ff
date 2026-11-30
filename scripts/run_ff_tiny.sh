#!/usr/bin/env bash
# Compile and run the Secure FF Tiny prototype under MP-SPDZ Rep3 Ring.
#
# Usage: run_ff_tiny.sh <input-dir> <out-dir> <mode> [diag|prod]
#   mode = components | train
# Inputs are read through MP-SPDZ's `-IF <input-dir>/Input` runtime option, so
# Player-Data/Input-P*-0 is never read or overwritten.  Compile output, party
# logs, and a command record are written into <out-dir> (must not exist yet).
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
    echo "Usage: $0 <input-dir> <out-dir> <components|train> [diag|prod]" >&2
    exit 2
fi
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MP_SPDZ_ROOT="${MP_SPDZ_ROOT:-}"
MP_SPDZ_PYTHON="${MP_SPDZ_PYTHON:-python3}"
INPUT_DIR="$(cd "$1" && pwd)"
OUT_DIR="$2"
shift 2
PROGRAM_ARGS=("$@")                       # e.g. train diag
SOURCE="$REPO_ROOT/mpc/programs/ff/ff_tiny.mpc"

if [[ -z "$MP_SPDZ_ROOT" || ! -x "$MP_SPDZ_ROOT/Scripts/compile-run.py" ]]; then
    echo "MP_SPDZ_ROOT must point to an MP-SPDZ installation" >&2; exit 1
fi
for p in 0 1 2; do
    [[ -f "$INPUT_DIR/Input-P$p-0" ]] || { echo "missing $INPUT_DIR/Input-P$p-0" >&2; exit 1; }
done
if [[ -e "$OUT_DIR" ]]; then
    echo "refusing to reuse existing output directory: $OUT_DIR" >&2; exit 1
fi
mkdir -p "$OUT_DIR"
OUT_DIR="$(cd "$OUT_DIR" && pwd)"

TARGET="$MP_SPDZ_ROOT/Programs/Source/ff_tiny.mpc"
cp -- "$SOURCE" "$TARGET.$$.tmp" && cmp -- "$SOURCE" "$TARGET.$$.tmp" \
    && mv -f -- "$TARGET.$$.tmp" "$TARGET"

SCHEDULE="ff_tiny-$(IFS=-; echo "${PROGRAM_ARGS[*]}")"
CMD=("$MP_SPDZ_PYTHON" Scripts/compile-run.py -M -E ring ff_tiny "${PROGRAM_ARGS[@]}" -- -IF "$INPUT_DIR/Input")
{
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "cwd: $MP_SPDZ_ROOT"
    echo "command: env -u DEBUG ${CMD[*]}"
    echo "source: $SOURCE"
    echo "schedule: $SCHEDULE"
} > "$OUT_DIR/command.txt"

rm -f "$MP_SPDZ_ROOT"/logs/"$SCHEDULE"-[0-2]
(
    cd "$MP_SPDZ_ROOT"
    env -u DEBUG "${CMD[@]}"
) > "$OUT_DIR/run_stdout.log" 2> "$OUT_DIR/run_stderr.log" || STATUS=$?
STATUS="${STATUS:-0}"
for p in 0 1 2; do
    cp -- "$MP_SPDZ_ROOT/logs/$SCHEDULE-$p" "$OUT_DIR/party$p.log" 2>/dev/null || true
done
echo "exit_status: $STATUS" >> "$OUT_DIR/command.txt"
echo "exit status $STATUS; artifacts in $OUT_DIR"
exit "$STATUS"
