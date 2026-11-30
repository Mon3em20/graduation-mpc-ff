#!/usr/bin/env bash
# SECURE-FF-MATCHED-v1 runner.  THE `run` SUBCOMMAND STARTS THE THREE MPC PARTY PROCESSES FOR THE FULL EXPERIMENT:
# it is meant to be executed manually by the repository owner and refuses to run unless
# SECURE_FF_CONFIRM_RUN=yes is set.  `preflight` and `compile` never start party processes.
#
#   scripts/run_secure_ff_matched.sh preflight <bundle-dir> [full|mini]
#   scripts/run_secure_ff_matched.sh compile   <out-dir> [full|mini]
#   SECURE_FF_CONFIRM_RUN=yes scripts/run_secure_ff_matched.sh run <bundle-dir> <out-dir> [full|mini]
#
# Compile : python3 compile.py -M -E ring ff_matched [mini]   (the compile half of `compile-run.py -M -E ring`)
# Run     : Scripts/ring.sh <schedule> -IF <bundle-dir>/Input  (the run half: compile-run.py execs this script)
# Inputs come from <bundle-dir> via -IF; MP-SPDZ/Player-Data/Input-P*-0 is neither read nor written.
set -euo pipefail

PINNED_COMMIT="113c4e47dd94bca9ecab029d2f0abe649bea5c52"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SOURCE="$REPO_ROOT/mpc/programs/ff/ff_matched.mpc"
MP_SPDZ_ROOT="${MP_SPDZ_ROOT:-}"
MP_SPDZ_PYTHON="${MP_SPDZ_PYTHON:-python3}"

usage() { sed -n '2,13p' "$0" >&2; exit 2; }
[[ $# -ge 2 ]] || usage
CMD="$1"; shift

need_mpspdz() {
    [[ -n "$MP_SPDZ_ROOT" && -x "$MP_SPDZ_ROOT/Scripts/ring.sh" && -f "$MP_SPDZ_ROOT/compile.py" ]] || {
        echo "MP_SPDZ_ROOT must point to an MP-SPDZ installation (export MP_SPDZ_ROOT=\$HOME/MP-SPDZ)" >&2; exit 1; }
    [[ -x "$MP_SPDZ_ROOT/replicated-ring-party.x" ]] || { echo "replicated-ring-party.x not built" >&2; exit 1; }
    local head; head="$(git -C "$MP_SPDZ_ROOT" rev-parse HEAD)"
    [[ "$head" == "$PINNED_COMMIT" ]] || { echo "MP-SPDZ commit $head != pinned $PINNED_COMMIT" >&2; exit 1; }
}

profile_args() {            # prints the compile-time program arguments for a profile
    case "$1" in full) echo "";; mini) echo "mini";; *) echo "unknown profile $1" >&2; exit 2;; esac
}

check_bundle() {            # <bundle> <profile>: files, hashes, verification summary, profile match
    local bundle="$1" profile="$2"
    for p in 0 1 2; do [[ -f "$bundle/Input-P$p-0" ]] || { echo "missing $bundle/Input-P$p-0" >&2; exit 1; }; done
    [[ -f "$bundle/metadata.json" && -f "$bundle/verification_summary.json" ]] || {
        echo "bundle needs metadata.json and verification_summary.json (run scripts/verify/verify_secure_ff_matched_inputs.py --write-summary)" >&2; exit 1; }
    SOURCE_FILE="$SOURCE" python3 - "$bundle" "$profile" <<'PY'
import hashlib, json, os, sys
from pathlib import Path
b, profile = Path(sys.argv[1]), sys.argv[2]
meta = json.loads((b / "metadata.json").read_text())
summ = json.loads((b / "verification_summary.json").read_text())
assert meta["profile"] == profile, f"bundle profile {meta['profile']} != requested {profile}"
assert summ["all_pass"] is True, "verification_summary.json does not report all_pass"
for name, digest in meta["sha256"].items():
    h = hashlib.sha256()
    with open(b / name, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == digest, f"{name} sha256 differs from metadata"
src = hashlib.sha256(Path(os.environ["SOURCE_FILE"]).read_bytes()).hexdigest()
assert meta["source_sha256"]["program"] == src, "ff_matched.mpc changed since the inputs were prepared (regenerate the bundle)"
print("bundle ok:", b, "profile", profile, "seed", meta["utility_seed"])
PY
}

player_data_manifest() {    # INFORMATIONAL human-readable listing (names, sizes, mtimes only; contents never read).
    # NOT used for the H13 pass/fail decision: `ls` right-aligns the size column, so a one-digit growth of any
    # runtime dump changes the padding of every line.  H13 uses protected_inputs_{before,after}.json below.
    ( cd "$MP_SPDZ_ROOT/Player-Data" 2>/dev/null && ls -la --time-style=full-iso | sort -k9 ) || true
}

protected_inputs_manifest() {   # <out.json>: existence, size, mtime_ns of Input-P{0,1,2}-0 (os.stat only)
    python3 "$REPO_ROOT/scripts/protected_inputs_manifest.py" "$MP_SPDZ_ROOT/Player-Data" "$1"
}

case "$CMD" in
preflight)
    BUNDLE="$(cd "$1" && pwd)"; PROFILE="${2:-full}"
    need_mpspdz
    check_bundle "$BUNDLE" "$PROFILE"
    echo "MP-SPDZ root : $MP_SPDZ_ROOT (commit $PINNED_COMMIT)"
    echo "source sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"
    echo "python       : $("$MP_SPDZ_PYTHON" --version 2>&1)"
    echo "memory       : $(grep -E 'MemAvailable|SwapFree' /proc/meminfo | tr -s ' ' | tr '\n' ';')"
    echo "disk (output): $(df -h "$REPO_ROOT" | tail -1)"
    echo "Player-Data  : $(player_data_manifest | wc -l) entries (not modified by this runner)"
    echo "preflight OK (no compilation, no party process)"
    ;;
compile)
    OUT_DIR="$1"; PROFILE="${2:-full}"
    need_mpspdz
    [[ ! -e "$OUT_DIR" ]] || { echo "refusing to reuse existing output directory: $OUT_DIR" >&2; exit 1; }
    mkdir -p "$OUT_DIR"; OUT_DIR="$(cd "$OUT_DIR" && pwd)"
    read -r -a PROGRAM_ARGS <<< "$(profile_args "$PROFILE")"
    TARGET="$MP_SPDZ_ROOT/Programs/Source/ff_matched.mpc"
    cp -- "$SOURCE" "$TARGET.$$.tmp" && cmp -- "$SOURCE" "$TARGET.$$.tmp" && mv -f -- "$TARGET.$$.tmp" "$TARGET"
    COMPILE_CMD=("$MP_SPDZ_PYTHON" compile.py -M -E ring ff_matched "${PROGRAM_ARGS[@]}")
    { echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "cwd: $MP_SPDZ_ROOT"
      echo "compile_command: env -u DEBUG ${COMPILE_CMD[*]}"; echo "source: $SOURCE"
      echo "source_sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"; } > "$OUT_DIR/command.txt"
    CSTATUS=0
    ( cd "$MP_SPDZ_ROOT" && env -u DEBUG /usr/bin/time -f "compile_wall_seconds=%e compile_peak_rss_kb=%M" \
        -o "$OUT_DIR/compile_time.txt" "${COMPILE_CMD[@]}" ) > "$OUT_DIR/compile_stdout.log" 2> "$OUT_DIR/compile_stderr.log" || CSTATUS=$?
    echo "compile_exit_status: $CSTATUS" >> "$OUT_DIR/command.txt"
    echo "COMPILE ONLY (no party process started). exit=$CSTATUS; artifacts in $OUT_DIR"
    exit "$CSTATUS"
    ;;
run)
    [[ $# -ge 2 ]] || usage
    [[ "${SECURE_FF_CONFIRM_RUN:-}" == "yes" ]] || {
        echo "REFUSING TO RUN: this starts the three MPC party processes of the full experiment." >&2
        echo "Set SECURE_FF_CONFIRM_RUN=yes to confirm that you are the repository owner doing the manual run." >&2
        exit 3; }
    BUNDLE="$(cd "$1" && pwd)"; OUT_DIR="$2"; PROFILE="${3:-full}"
    need_mpspdz
    check_bundle "$BUNDLE" "$PROFILE"
    [[ ! -e "$OUT_DIR" ]] || { echo "refusing to reuse existing output directory: $OUT_DIR" >&2; exit 1; }
    mkdir -p "$OUT_DIR"; OUT_DIR="$(cd "$OUT_DIR" && pwd)"
    read -r -a PROGRAM_ARGS <<< "$(profile_args "$PROFILE")"
    TARGET="$MP_SPDZ_ROOT/Programs/Source/ff_matched.mpc"
    cp -- "$SOURCE" "$TARGET.$$.tmp" && cmp -- "$SOURCE" "$TARGET.$$.tmp" && mv -f -- "$TARGET.$$.tmp" "$TARGET"
    SCHEDULE="ff_matched$([[ ${#PROGRAM_ARGS[@]} -gt 0 ]] && echo "-${PROGRAM_ARGS[*]}" || true)"
    COMPILE_CMD=("$MP_SPDZ_PYTHON" compile.py -M -E ring ff_matched "${PROGRAM_ARGS[@]}")
    RUN_CMD=(Scripts/ring.sh "$SCHEDULE" -IF "$BUNDLE/Input")
    player_data_manifest > "$OUT_DIR/player_data_manifest_before.txt"
    protected_inputs_manifest "$OUT_DIR/protected_inputs_before.json"
    { echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "cwd: $MP_SPDZ_ROOT"
      echo "compile_command: env -u DEBUG ${COMPILE_CMD[*]}"
      echo "run_command: env -u DEBUG prefix='/usr/bin/time -f %M -a -o rss_kb.txt' ${RUN_CMD[*]}"
      echo "source: $SOURCE"; echo "source_sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"
      echo "bundle: $BUNDLE"; echo "schedule: $SCHEDULE"; echo "profile: $PROFILE"
      sha256sum "$BUNDLE"/Input-P?-0; } > "$OUT_DIR/command.txt"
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
    for p in 0 1 2; do cp -- "$MP_SPDZ_ROOT/logs/$SCHEDULE-$p" "$OUT_DIR/party$p.log" 2>/dev/null || true; done
    player_data_manifest > "$OUT_DIR/player_data_manifest_after.txt"
    protected_inputs_manifest "$OUT_DIR/protected_inputs_after.json"
    echo "run_exit_status: $RSTATUS" >> "$OUT_DIR/command.txt"
    echo "exit status compile=$CSTATUS run=$RSTATUS; artifacts in $OUT_DIR"
    exit "$RSTATUS"
    ;;
*) usage ;;
esac
