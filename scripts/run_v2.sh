#!/usr/bin/env bash
# PARITY-v2 runner: ONE runner, ONE compile command and ONE measurement scope for Secure BP-v2 and Secure FF-v2.
#
#   scripts/run_v2.sh compile <bp_v2|ff_v2> <full|mini|probe> <arg> <out-dir>
#   V2_CONFIRM_RUN=yes scripts/run_v2.sh run <bp_v2|ff_v2> <full|mini> <arg> <bundle-dir> <out-dir>
#   (full profile additionally needs V2_CONFIRM_FULL=yes -- the repository owner's manual decision)
#
#   <arg>: bp_v2 -> lr tag (lr0.05, lr0.3; suffix _h1 = 1-hidden-layer depth control, needs an h1 bundle);  ff_v2 -> variant (B, B_C1, B_C2, B_C3, B_C1_C2, ...)
#
# Same for both programs: `compile.py -M -E ring` (no -l), compile timed separately (/usr/bin/time), run wall time
# excludes compilation, peak RSS per party process (prefix /usr/bin/time %M), party logs copied, inputs only via
# -IF <bundle>/Input (Player-Data inputs never read or written; manifest before/after), never an existing out-dir.
set -euo pipefail
PINNED_COMMIT="113c4e47dd94bca9ecab029d2f0abe649bea5c52"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MP_SPDZ_ROOT="${MP_SPDZ_ROOT:-$HOME/MP-SPDZ}"
MP_SPDZ_PYTHON="${MP_SPDZ_PYTHON:-python3}"

usage() { sed -n '2,13p' "$0" >&2; exit 2; }
[[ $# -ge 5 ]] || usage
CMD="$1"; PROG="$2"; PROFILE="$3"; ARG="$4"; shift 4
case "$PROG" in bp_v2|ff_v2) ;; *) echo "program must be bp_v2 or ff_v2" >&2; exit 2;; esac
case "$PROFILE" in full|mini|probe|probe2) ;; *) echo "profile must be full, mini, probe or probe2" >&2; exit 2;; esac
BUNDLE_PROFILE="$PROFILE"; [[ "$PROFILE" == probe* ]] && BUNDLE_PROFILE=full   # cost probe reads the start of the full bundle
case "$PROG:$ARG" in
  bp_v2:lr[0-9]*) ;;
  ff_v2:B|ff_v2:B_*) ;;
  *) echo "bad argument '$ARG' for $PROG" >&2; exit 2;;
esac
SOURCE="$REPO_ROOT/mpc/programs/v2/$PROG.mpc"
SCHEDULE="$PROG-$PROFILE-$ARG"
COMPILE_CMD=("$MP_SPDZ_PYTHON" compile.py -M -E ring "$PROG" "$PROFILE" "$ARG")

need_mpspdz() {
    [[ -x "$MP_SPDZ_ROOT/Scripts/ring.sh" && -f "$MP_SPDZ_ROOT/compile.py" && -x "$MP_SPDZ_ROOT/replicated-ring-party.x" ]] || {
        echo "MP_SPDZ_ROOT=$MP_SPDZ_ROOT is not a built MP-SPDZ installation" >&2; exit 1; }
    local head; head="$(git -C "$MP_SPDZ_ROOT" rev-parse HEAD)"
    [[ "$head" == "$PINNED_COMMIT" ]] || { echo "MP-SPDZ commit $head != pinned $PINNED_COMMIT" >&2; exit 1; }
}
refuse_bad_out() {
    [[ ! -e "$1" ]] || { echo "refusing to reuse existing output directory: $1" >&2; exit 1; }
    case "$(realpath -m "$1")" in
      "$REPO_ROOT"/results/mpc/ff/matched/*|"$REPO_ROOT"/results/mpc/ff/codesign/*|"$REPO_ROOT"/results/mpc/bp/*)
        echo "refusing to write inside historical results" >&2; exit 1;;
    esac
}
check_bundle() {   # metadata.json sha256 + profile must match
    python3 - "$1" "$BUNDLE_PROFILE" "$PROG" "$ARG" <<'PY'
import hashlib, json, sys
from pathlib import Path
b, profile, prog, arg = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
meta = json.loads((b / "metadata.json").read_text())
assert meta["profile"] == profile, f"bundle profile {meta['profile']} != {profile}"
assert meta.get("utility_seed") == 42 or meta.get("seed") == 42 or meta.get("utility_seed") is not None
if prog == "bp_v2":
    assert meta["experiment_id"] == "PARITY-v2-BP", "bp_v2 needs a PARITY-v2-BP bundle (validation/test first)"
    want = 1 if arg.endswith("_h1") else 2      # depth control: parameter layout must match the program
    assert meta.get("hidden_layers", 2) == want, f"bundle has {meta.get('hidden_layers', 2)} hidden layers, {arg} needs {want}"
else:
    assert meta["experiment_id"] == "SECURE-FF-MATCHED-v1", "ff_v2 reads the SECURE-FF-MATCHED-v1 bundle"
for name, digest in meta["sha256"].items():
    h = hashlib.sha256()
    with open(b / name, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    assert h.hexdigest() == digest, f"{name}: sha256 differs from metadata"
print("bundle ok:", b, meta["experiment_id"], profile, "seed", meta.get("utility_seed"))
PY
}
stage_source() {
    local target="$MP_SPDZ_ROOT/Programs/Source/$PROG.mpc"
    cp -- "$SOURCE" "$target.$$.tmp" && cmp -- "$SOURCE" "$target.$$.tmp" && mv -f -- "$target.$$.tmp" "$target"
}
do_compile() {   # <out-dir>
    stage_source
    ( cd "$MP_SPDZ_ROOT" && env -u DEBUG /usr/bin/time -f "compile_wall_seconds=%e compile_peak_rss_kb=%M" \
        -o "$1/compile_time.txt" "${COMPILE_CMD[@]}" ) > "$1/compile_stdout.log" 2> "$1/compile_stderr.log"
}
header() {
    echo "date: $(date -u +%Y-%m-%dT%H:%M:%SZ)"; echo "program: $PROG"; echo "profile: $PROFILE"; echo "arg: $ARG"
    echo "cwd: $MP_SPDZ_ROOT"; echo "compile_command: env -u DEBUG ${COMPILE_CMD[*]}"
    echo "source: $SOURCE"; echo "source_sha256: $(sha256sum "$SOURCE" | cut -d' ' -f1)"
    echo "mp_spdz_commit: $(git -C "$MP_SPDZ_ROOT" rev-parse HEAD)"; echo "host: $(uname -srm)"
    echo "repo_head: $(git -C "$REPO_ROOT" rev-parse HEAD)"
}

case "$CMD" in
compile)
    OUT="$1"; need_mpspdz; refuse_bad_out "$OUT"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
    header > "$OUT/command.txt"
    S=0; do_compile "$OUT" || S=$?
    echo "compile_exit_status: $S" >> "$OUT/command.txt"; echo "compile only; exit=$S; $OUT"; exit $S
    ;;
run)
    [[ $# -ge 2 ]] || usage
    BUNDLE="$(cd "$1" && pwd)"; OUT="$2"
    [[ "${V2_CONFIRM_RUN:-}" == "yes" ]] || { echo "REFUSING: starts 3 MPC parties; set V2_CONFIRM_RUN=yes" >&2; exit 3; }
    [[ "$PROFILE" != "full" || "${V2_CONFIRM_FULL:-}" == "yes" ]] || {
        echo "REFUSING the full profile: set V2_CONFIRM_FULL=yes (owner's decision)" >&2; exit 3; }
    need_mpspdz; check_bundle "$BUNDLE"; refuse_bad_out "$OUT"; mkdir -p "$OUT"; OUT="$(cd "$OUT" && pwd)"
    RUN_CMD=(Scripts/ring.sh "$SCHEDULE" -IF "$BUNDLE/Input")
    python3 "$REPO_ROOT/scripts/protected_inputs_manifest.py" "$MP_SPDZ_ROOT/Player-Data" "$OUT/protected_inputs_before.json"
    { header; echo "run_command: env -u DEBUG prefix='/usr/bin/time -f %M -a -o rss_kb.txt' ${RUN_CMD[*]}"
      echo "bundle: $BUNDLE"; echo "schedule: $SCHEDULE"; sha256sum "$BUNDLE"/Input-P?-0; } > "$OUT/command.txt"
    S=0; do_compile "$OUT" || S=$?
    echo "compile_exit_status: $S" >> "$OUT/command.txt"
    [[ $S -eq 0 ]] || { echo "compile failed ($S); see $OUT" >&2; exit $S; }
    ( cd "$MP_SPDZ_ROOT" && sha256sum "Programs/Schedules/$SCHEDULE.sch" ) >> "$OUT/command.txt"
    rm -f "$MP_SPDZ_ROOT"/logs/"$SCHEDULE"-[0-2]
    R=0
    ( cd "$MP_SPDZ_ROOT" && env -u DEBUG prefix="/usr/bin/time -f %M -a -o $OUT/rss_kb.txt" \
        /usr/bin/time -f "run_wall_seconds=%e" -o "$OUT/run_time.txt" "${RUN_CMD[@]}" ) \
        > "$OUT/run_stdout.log" 2> "$OUT/run_stderr.log" || R=$?
    for p in 0 1 2; do cp -- "$MP_SPDZ_ROOT/logs/$SCHEDULE-$p" "$OUT/party$p.log" 2>/dev/null || true; done
    python3 "$REPO_ROOT/scripts/protected_inputs_manifest.py" "$MP_SPDZ_ROOT/Player-Data" "$OUT/protected_inputs_after.json"
    echo "run_exit_status: $R" >> "$OUT/command.txt"
    echo "exit compile=$S run=$R; $OUT"; exit $R
    ;;
*) usage ;;
esac
