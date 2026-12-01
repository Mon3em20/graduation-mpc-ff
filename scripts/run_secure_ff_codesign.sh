#!/usr/bin/env bash
# SECURE-FF-CODESIGN-v1 runner for variant A (ff_codesign_base, lr 0.03, secret L2 norm) and B (ff_codesign_fixednorm, lr 0.03,
# public scale).  Separate from run_secure_ff_matched.sh (M0), which is untouched.
#
#   scripts/run_secure_ff_codesign.sh preflight <A|B> <bundle-dir> [full|mini]
#   scripts/run_secure_ff_codesign.sh compile   <A|B> <out-dir>    [full|mini]          (compile only, no party process)
#   SECURE_FF_CODESIGN_CONFIRM_RUN=yes  scripts/run_secure_ff_codesign.sh run <A|B> <bundle-dir> <out-dir> mini
#   SECURE_FF_CODESIGN_CONFIRM_RUN=yes SECURE_FF_CODESIGN_CONFIRM_FULL=yes \
#                                       scripts/run_secure_ff_codesign.sh run <A|B> <bundle-dir> <out-dir> full
#
# `run` starts three MPC party processes.  The FULL profile additionally requires SECURE_FF_CODESIGN_CONFIRM_FULL=yes (the
# repository owner's manual decision).  Every run compiles first (no stale bytecode), writes ONLY to the new <out-dir>
# (refused if it exists or lies inside results/mpc/ff/matched/), reads inputs only through -IF <bundle>/Input and never
# touches MP-SPDZ/Player-Data/Input-P*-0.  MPC randomness (masks, preprocessing, sampler bits) is fresh in every execution.
set -euo pipefail
PINNED_COMMIT="113c4e47dd94bca9ecab029d2f0abe649bea5c52"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MP_SPDZ_ROOT="${MP_SPDZ_ROOT:-}"
MP_SPDZ_PYTHON="${MP_SPDZ_PYTHON:-python3}"
LR="0.03"

usage() { sed -n '2,14p' "$0" >&2; exit 2; }
[[ $# -ge 3 ]] || usage
CMD="$1"; VARIANT="$2"; shift 2
case "$VARIANT" in
  A) PROG=ff_codesign_base;;
  B) PROG=ff_codesign_fixednorm;;
  *) echo "variant must be A or B" >&2; exit 2;;
esac
SOURCE="$REPO_ROOT/mpc/programs/ff/$PROG.mpc"

need_mpspdz() {
    [[ -n "$MP_SPDZ_ROOT" && -x "$MP_SPDZ_ROOT/Scripts/ring.sh" && -f "$MP_SPDZ_ROOT/compile.py" ]] || {
        echo "MP_SPDZ_ROOT must point to an MP-SPDZ installation (export MP_SPDZ_ROOT=\$HOME/MP-SPDZ)" >&2; exit 1; }
    [[ -x "$MP_SPDZ_ROOT/replicated-ring-party.x" ]] || { echo "replicated-ring-party.x not built" >&2; exit 1; }
    local head; head="$(git -C "$MP_SPDZ_ROOT" rev-parse HEAD)"
    [[ "$head" == "$PINNED_COMMIT" ]] || { echo "MP-SPDZ commit $head != pinned $PINNED_COMMIT" >&2; exit 1; }
}
profile_args() { case "$1" in full) echo "";; mini) echo "mini";; *) echo "unknown profile $1" >&2; exit 2;; esac; }

check_generated() {   # the committed programs must equal what the generator produces for lr 0.03
    python3 "$REPO_ROOT/scripts/build_ff_codesign_programs.py" --lr "$LR" --check || {
        echo "generated programs are stale: run scripts/build_ff_codesign_programs.py --lr $LR" >&2; exit 1; }
}

check_bundle() {      # <bundle> <profile>: files, hashes, verification summary, profile, derived-from program hash
    local bundle="$1" profile="$2"
    for p in 0 1 2; do [[ -f "$bundle/Input-P$p-0" ]] || { echo "missing $bundle/Input-P$p-0" >&2; exit 1; }; done
    [[ -f "$bundle/metadata.json" && -f "$bundle/verification_summary.json" ]] || { echo "bundle needs metadata.json and verification_summary.json" >&2; exit 1; }
    SOURCE_FILE="$SOURCE" MATCHED_FILE="$REPO_ROOT/mpc/programs/ff/ff_matched.mpc" python3 - "$bundle" "$profile" <<'PY'
import hashlib, json, os, re, sys
from pathlib import Path
b, profile = Path(sys.argv[1]), sys.argv[2]
meta = json.loads((b / "metadata.json").read_text())
summ = json.loads((b / "verification_summary.json").read_text())
assert meta["profile"] == profile, f"bundle profile {meta['profile']} != requested {profile}"
assert meta["utility_seed"] == 42 and meta["split_seed"] == 42, "bundle is not the seed-42 bundle"
assert summ["all_pass"] is True, "verification_summary.json does not report all_pass"
for name, digest in meta["sha256"].items():
    h = hashlib.sha256()
    with open(b / name, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == digest, f"{name} sha256 differs from metadata (stale or modified input)"
matched = hashlib.sha256(Path(os.environ["MATCHED_FILE"]).read_bytes()).hexdigest()
header = re.search(r"source SHA-256 (\w{64})", Path(os.environ["SOURCE_FILE"]).read_text()).group(1)
assert meta["source_sha256"]["program"] == matched == header, "bundle / ff_matched.mpc / derived-program header hashes disagree"
print("bundle ok:", b, "profile", profile, "seed", meta["utility_seed"], "(derived from ff_matched.mpc", matched[:12] + ")")
PY
}
protected_inputs_manifest() { python3 "$REPO_ROOT/scripts/protected_inputs_manifest.py" "$MP_SPDZ_ROOT/Player-Data" "$1"; }

refuse_bad_out() {    # <out-dir>
    local out="$1"
    [[ ! -e "$out" ]] || { echo "refusing to reuse existing output directory: $out" >&2; exit 1; }
    case "$(realpath -m "$out")" in
      "$REPO_ROOT"/results/mpc/ff/matched/*) echo "refusing to write inside the historical M0 results" >&2; exit 1;;
    esac
}

stage_source() {
    local target="$MP_SPDZ_ROOT/Programs/Source/$PROG.mpc"
    cp -- "$SOURCE" "$target.$$.tmp" && cmp -- "$SOURCE" "$target.$$.tmp" && mv -f -- "$target.$$.tmp" "$target"
}

case "$CMD" in
preflight)
    BUNDLE="$(cd "$1" && pwd)"; PROFILE="${2:-full}"
    need_mpspdz; check_generated; check_bundle "$BUNDLE" "$PROFILE"
    echo "variant $VARIANT -> $PROG (lr $LR)"; echo "MP-SPDZ root : $MP_SPDZ_ROOT (commit $PINNED_COMMIT)"
    echo "source sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"
    echo "memory       : $(grep -E 'MemAvailable|SwapFree' /proc/meminfo | tr -s ' ' | tr '\n' ';')"
    echo "disk (output): $(df -h "$REPO_ROOT" | tail -1)"
    echo "preflight OK (no compilation, no party process)"
    ;;
compile)
    OUT_DIR="$1"; PROFILE="${2:-full}"
    need_mpspdz; check_generated; refuse_bad_out "$OUT_DIR"
    mkdir -p "$OUT_DIR"; OUT_DIR="$(cd "$OUT_DIR" && pwd)"
    read -r -a PROGRAM_ARGS <<< "$(profile_args "$PROFILE")"
    stage_source
    COMPILE_CMD=("$MP_SPDZ_PYTHON" compile.py -M -E ring "$PROG" "${PROGRAM_ARGS[@]}")
    { echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "variant: $VARIANT"; echo "cwd: $MP_SPDZ_ROOT"
      echo "compile_command: env -u DEBUG ${COMPILE_CMD[*]}"; echo "source: $SOURCE"
      echo "source_sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"; } > "$OUT_DIR/command.txt"
    CSTATUS=0
    ( cd "$MP_SPDZ_ROOT" && env -u DEBUG /usr/bin/time -f "compile_wall_seconds=%e compile_peak_rss_kb=%M" \
        -o "$OUT_DIR/compile_time.txt" "${COMPILE_CMD[@]}" ) > "$OUT_DIR/compile_stdout.log" 2> "$OUT_DIR/compile_stderr.log" || CSTATUS=$?
    echo "compile_exit_status: $CSTATUS" >> "$OUT_DIR/command.txt"
    echo "COMPILE ONLY (no party process started). exit=$CSTATUS; artifacts in $OUT_DIR"; exit "$CSTATUS"
    ;;
run)
    [[ $# -ge 3 ]] || usage
    BUNDLE="$(cd "$1" && pwd)"; OUT_DIR="$2"; PROFILE="$3"
    [[ "${SECURE_FF_CODESIGN_CONFIRM_RUN:-}" == "yes" ]] || {
        echo "REFUSING TO RUN: this starts the three MPC party processes. Set SECURE_FF_CODESIGN_CONFIRM_RUN=yes." >&2; exit 3; }
    if [[ "$PROFILE" == "full" && "${SECURE_FF_CODESIGN_CONFIRM_FULL:-}" != "yes" ]]; then
        echo "REFUSING the FULL profile: set SECURE_FF_CODESIGN_CONFIRM_FULL=yes (manual decision of the repository owner)." >&2; exit 3; fi
    need_mpspdz; check_generated; check_bundle "$BUNDLE" "$PROFILE"; refuse_bad_out "$OUT_DIR"
    mkdir -p "$OUT_DIR"; OUT_DIR="$(cd "$OUT_DIR" && pwd)"
    read -r -a PROGRAM_ARGS <<< "$(profile_args "$PROFILE")"
    stage_source
    SCHEDULE="$PROG$([[ ${#PROGRAM_ARGS[@]} -gt 0 ]] && echo "-${PROGRAM_ARGS[*]}" || true)"
    COMPILE_CMD=("$MP_SPDZ_PYTHON" compile.py -M -E ring "$PROG" "${PROGRAM_ARGS[@]}")
    RUN_CMD=(Scripts/ring.sh "$SCHEDULE" -IF "$BUNDLE/Input")
    protected_inputs_manifest "$OUT_DIR/protected_inputs_before.json"
    { echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "variant: $VARIANT"; echo "cwd: $MP_SPDZ_ROOT"
      echo "compile_command: env -u DEBUG ${COMPILE_CMD[*]}"
      echo "run_command: env -u DEBUG prefix='/usr/bin/time -f %M -a -o rss_kb.txt' ${RUN_CMD[*]}"
      echo "source: $SOURCE"; echo "source_sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"
      echo "bundle: $BUNDLE"; echo "schedule: $SCHEDULE"; echo "profile: $PROFILE"
      echo "mp_spdz_commit: $(git -C "$MP_SPDZ_ROOT" rev-parse HEAD)"; echo "host: $(uname -srm)"
      sha256sum "$BUNDLE"/Input-P?-0; } > "$OUT_DIR/command.txt"
    CSTATUS=0
    ( cd "$MP_SPDZ_ROOT" && env -u DEBUG /usr/bin/time -f "compile_wall_seconds=%e compile_peak_rss_kb=%M" \
        -o "$OUT_DIR/compile_time.txt" "${COMPILE_CMD[@]}" ) > "$OUT_DIR/compile_stdout.log" 2> "$OUT_DIR/compile_stderr.log" || CSTATUS=$?
    echo "compile_exit_status: $CSTATUS" >> "$OUT_DIR/command.txt"
    [[ $CSTATUS -eq 0 ]] || { echo "compile failed ($CSTATUS); see $OUT_DIR" >&2; exit "$CSTATUS"; }
    ( cd "$MP_SPDZ_ROOT" && sha256sum "Programs/Schedules/$SCHEDULE.sch" ) >> "$OUT_DIR/command.txt"
    ( cd "$MP_SPDZ_ROOT" && find Programs/Bytecode -name "$SCHEDULE-*.bc" -newer "$SOURCE" -exec sha256sum {} + | sort -k2 ) > "$OUT_DIR/bytecode_sha256.txt" || true
    rm -f "$MP_SPDZ_ROOT"/logs/"$SCHEDULE"-[0-2] "$OUT_DIR/rss_kb.txt"
    RSTATUS=0
    ( cd "$MP_SPDZ_ROOT" && env -u DEBUG prefix="/usr/bin/time -f %M -a -o $OUT_DIR/rss_kb.txt" \
        /usr/bin/time -f "run_wall_seconds=%e" -o "$OUT_DIR/run_time.txt" "${RUN_CMD[@]}" ) \
        > "$OUT_DIR/run_stdout.log" 2> "$OUT_DIR/run_stderr.log" || RSTATUS=$?
    for p in 0 1 2; do cp -- "$MP_SPDZ_ROOT/logs/$SCHEDULE-$p" "$OUT_DIR/party$p.log" 2>/dev/null || true; done
    protected_inputs_manifest "$OUT_DIR/protected_inputs_after.json"
    echo "run_exit_status: $RSTATUS" >> "$OUT_DIR/command.txt"
    echo "exit status compile=$CSTATUS run=$RSTATUS; artifacts in $OUT_DIR"
    exit "$RSTATUS"
    ;;
*) usage ;;
esac
