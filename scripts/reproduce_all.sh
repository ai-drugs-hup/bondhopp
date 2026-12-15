#!/bin/bash
#
# Reproduce the paper's results from the released weights and check them against expected_results/.
#
# Usage:
#   scripts/reproduce_all.sh [part ...]      parts: weights regressor split pdbbind crossdocked   (default: all five)
#
# Prerequisite: weights/ is part of the repository, and data/ comes from the later data archive (ARCHIVE.md), copied
# into the repository root. Nothing is retrained: the released weights are loaded, sampled from and scored.
#
#   weights      the six weight files: md5 sum, provenance, complete loading                       seconds, CPU
#   regressor    the pIC50 regressor on its 563 held-out compounds                                 seconds, CPU
#   split        the label cleaning and the 80/20 split of the regressor's data, replayed from the raw table, seconds, CPU
#   pdbbind      BONDHOPP_RUNS runs over 138 pockets x 100 molecules, then the checks               a GPU and the processed store
#   crossdocked  BONDHOPP_RUNS runs over 100 pockets x 100 molecules, then the checks               a GPU and the processed store
#
# Exact replay depends on the device, the software, the batch layout and the numerical execution on the GPU, so a fresh value
# is not expected to equal the printed one exactly. The benchmark parts apply the rule of
# pipelines/reproduce/check_benchmark.py, which asks whether the fresh value is consistent with the printed one given the noise
# of a sample this size. The header of that file says what the rule does and does not show.
#
# By default the K runs of a benchmark repeat one noise stream (see the header of check_benchmark.py). BONDHOPP_RESAMPLE_SEED=<n> takes separately
# seeded replicates instead: run k is sampled with --resample_seed <n + k - 1>.
#
# A finished run in $REPRODUCTION_DIR/runs (one with a RUN_DONE file) is reused, so an interrupted script can be started again,
# and it is reused with the layout it was made with (the line is printed from its RUN_RECORD.txt). A run is scored only if its own
# summary says that it is the run this call asks for, and that holds for a run just launched as much as for one that was found
# (pipelines/reproduce/run_identity.py): the benchmark's dataset and test split (no --limit_pockets), its pockets and attempts
# per pocket, the size of its novelty reference, the launcher's sampler settings and sigma schedule, the resample seed or none, the
# weight file's md5 when a weight file is in place, and with DOCK=1 the Vina protocol. A setting that the summary does not record
# is a mismatch. For the PDBBind row the part also needs the run's clash summary file, unless SKIP_CLASH=1. Otherwise the part
# fails and says why, and so it does for a run that did not finish or that a launcher is still writing. Whatever DOCK says,
# pipelines/reproduce/check_benchmark.py scores the Vina column only from a first run whose summary records the Vina protocol,
# and reports that metric as not computed (exit status 3) when it does not. Each part runs on its own, and a failed part does not
# stop the next one.
#
# Exit status: 0 when every part ran and agreed, 1 when a part failed or a metric disagrees, 3 when nothing disagrees but some
# metric could not be computed because its input is not part of this repository (the QuickVina 2.1 column, a CrossDocked
# docking that was not asked for).

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$REPO_ROOT" || exit 1
export PYTHONPATH="$REPO_ROOT"

PARTS=("$@")
if [ "${#PARTS[@]}" -eq 0 ]; then
    PARTS=(weights regressor split pdbbind crossdocked)
fi
for part in "${PARTS[@]}"; do
    case "$part" in
        weights|regressor|split|pdbbind|crossdocked) ;;
        *) echo "unknown part: $part (expected weights, regressor, split, pdbbind or crossdocked)" >&2; exit 2 ;;
    esac
done
mkdir -p "$REPRODUCTION_DIR"

part_weights() {
    "$BONDHOPP_PYTHON" pipelines/reproduce/check_weights.py --weights_dir "$WEIGHTS_DIR"
}

part_regressor() {
    require_file "$WEIGHTS_DIR/pic50_regressor/bondhopp_pic50_regressor.pt" "weights/ is part of the repository. Restore it with: git checkout -- weights"
    require_file "$ARCHIVE_DATA_DIR/egfr_chembl/clean/test.csv" "Copy data/ from the archive into the repository root."
    "$BONDHOPP_PYTHON" pipelines/reward_model/gvp/evaluate_regressor.py \
        --weights "$WEIGHTS_DIR/pic50_regressor/bondhopp_pic50_regressor.pt" \
        --labels "$ARCHIVE_DATA_DIR/egfr_chembl/clean/test.csv" \
        --pose-dir "$ARCHIVE_DATA_DIR/egfr_5cav/redocked_poses" \
        --expected "$EXPECTED_DIR/regressor.csv" \
        --out "$REPRODUCTION_DIR/regressor.json"
}

part_split() {
    require_file "$ARCHIVE_DATA_DIR/egfr_chembl/raw/ml-ready-egfr-regression.csv" "Copy data/ from the archive into the repository root."
    local out="$REPRODUCTION_DIR/label_cleaning"
    if [ ! -f "$out/thresh_0.50/test.csv" ]; then
        "$BONDHOPP_PYTHON" pipelines/reward_model/cleanlab/lightgbm_cleanlab_sweep.py \
            --input_csv "$ARCHIVE_DATA_DIR/egfr_chembl/raw/ml-ready-egfr-regression.csv" --out_dir "$out" --thresholds 0.5 || return 1
    fi
    "$BONDHOPP_PYTHON" pipelines/reproduce/check_split.py --replay "$out/thresh_0.50" --reference "$ARCHIVE_DATA_DIR/egfr_chembl/clean"
}

benchmark() {   # <pdbbind|crossdocked> <expected csv>
    local kind="$1" expected="$2" k tag out seed ckpt md5 finished
    local runs=() clashes=() dock=() sampling=() identity=()
    case "$kind" in
        pdbbind)     ckpt="$WEIGHTS_DIR/pretrain_pdbbind/bondhopp_pretrain_pdbbind.pt" ;;
        crossdocked) ckpt="$WEIGHTS_DIR/pretrain_crossdocked/bondhopp_pretrain_crossdocked.pt" ;;
    esac
    # The weight of a run is tied to the file in place by its md5. Three cases are told apart: no file (said out loud, and the
    # weight of a finished run is then not checked), a file whose md5 cannot be read (refused), and a file with its md5.
    # This function runs inside a || list, where set -e does not apply, so every failure here is tested by hand.
    md5=""
    if [ -f "$ckpt" ]; then
        md5=$(md5sum "$ckpt" | cut -d' ' -f1) || md5=""
        [ -n "$md5" ] || { echo "cannot read the md5 of $ckpt, so the weight of the runs cannot be checked" >&2; return 1; }
    else
        echo "NOTE: the weight file $ckpt is not in place, so the weight that a finished run was made with is not checked." >&2
    fi
    for k in $(seq 1 "$BONDHOPP_RUNS"); do
        tag="r$k"
        out="$REPRODUCTION_DIR/runs/$kind/$tag"
        seed=""
        sampling=()
        if [ -n "$BONDHOPP_RESAMPLE_SEED" ]; then
            seed=$((10#$BONDHOPP_RESAMPLE_SEED + k - 1))      # 10#: a seed written 08 is eight, not a bad octal number
            sampling=(--resample_seed "$seed")
        fi
        finished=0
        if [ -f "$out/RUN_DONE" ]; then
            finished=1
        elif [ -e "$out" ]; then
            echo "$out has no RUN_DONE: its run did not finish, or a launcher is still writing it. Make sure that none is running for it, then remove it and run again." >&2
            return 1
        else
            "$REPO_ROOT/scripts/run_benchmark.sh" "$kind" "$tag" ${sampling[@]+"${sampling[@]}"} || return 1
            [ -f "$out/RUN_DONE" ] || { echo "the launcher returned without writing $out/RUN_DONE" >&2; return 1; }
        fi
        # The same acceptance for a run that was just made and for one that was found: it is scored against the printed row
        # only if its own summary says that it is this benchmark, sampled as asked.
        identity=(--summary "$out/samples/$tag/summary.json" --kind "$kind")
        [ -z "$md5" ] || identity+=(--ckpt-md5 "$md5")
        [ -z "$seed" ] || identity+=(--resample-seed "$seed")
        [ "$DOCK" != 1 ] || identity+=(--dock)
        "$BONDHOPP_PYTHON" pipelines/reproduce/run_identity.py "${identity[@]}" || {
            echo "$out holds a run that is not the one this call asks for (the reasons are above). Move it away, or set REPRODUCTION_DIR to another folder." >&2
            return 1
        }
        if [ "$kind" = pdbbind ] && [ "$SKIP_CLASH" != 1 ] && [ ! -f "$out/clash/$tag/summary.json" ]; then
            echo "$out was made without the clash measurement, and this call asks for it. Move it away, or set SKIP_CLASH=1." >&2
            return 1
        fi
        if [ "$finished" = 1 ]; then
            echo "reusing the finished run $out: $(cat "$out/RUN_RECORD.txt" 2>/dev/null || echo 'no RUN_RECORD.txt')"
        fi
        runs+=(--run "$out/samples/$tag")
        if [ "$kind" = pdbbind ] && [ "$SKIP_CLASH" != 1 ]; then
            clashes+=(--clash "$out/clash/$tag")
        fi
    done
    if [ "$kind" = pdbbind ] && [ -n "$BONDHOPP_QVINA_RESULTS" ]; then
        dock=(--dock "$BONDHOPP_QVINA_RESULTS")
    fi
    "$BONDHOPP_PYTHON" pipelines/reproduce/check_benchmark.py --expected "$expected" "${runs[@]}" \
        ${clashes[@]+"${clashes[@]}"} ${dock[@]+"${dock[@]}"} --out "$REPRODUCTION_DIR/${kind}_check.csv"
}

part_pdbbind() { benchmark pdbbind "$EXPECTED_DIR/turbohopp_pdbbind.csv"; }
part_crossdocked() { benchmark crossdocked "$EXPECTED_DIR/crossdocked.csv"; }

n_fail=0
n_partial=0
SUMMARY=()
N_PARTS="${#PARTS[@]}"
for i in "${!PARTS[@]}"; do
    part="${PARTS[$i]}"
    echo
    echo "==> $((i + 1))/$N_PARTS  $part"
    rc=0
    ( "part_$part" ) || rc=$?
    case "$rc" in
        0) SUMMARY+=("$part: all agree") ;;
        3) SUMMARY+=("$part: nothing disagrees, but some metric was not computed"); n_partial=$((n_partial + 1)) ;;
        *) SUMMARY+=("$part: FAILED (exit status $rc)"); n_fail=$((n_fail + 1)) ;;
    esac
done

echo
echo "==> Summary"
printf '  %s\n' "${SUMMARY[@]}"
echo "Outputs in $REPRODUCTION_DIR"
if [ "$n_fail" -gt 0 ]; then
    exit 1
fi
if [ "$n_partial" -gt 0 ]; then
    exit 3
fi
