#!/bin/bash
#
# Sample one benchmark with a released weight file and score it with the evaluator that produced the paper's tables.
#
# Usage:
#   scripts/run_benchmark.sh <pdbbind|crossdocked> <tag> [extra evaluator arguments ...]
#
#   pdbbind      weights/pretrain_pdbbind      pdbbind_filtered_clean_recovered_allatom8   138 pockets x 100 molecules
#   crossdocked  weights/pretrain_crossdocked  crossdocked_allatom8                         100 pockets x 100 molecules
#
# Sampling uses 100 consistency steps and the edge cutoffs of the paper (none,5,5). The processed dataset must exist under
# $BONDHOPP_DATA (ARCHIVE.md: it is not part of the archive). Several GPUs, e.g. BONDHOPP_GPUS=0,1, split the test pockets
# between one process each; the shards are merged afterwards and the pooled diversity is recomputed over the merged set.
# The PDBBind run ends with the clash measurement (SKIP_CLASH=1 leaves it out). DOCK=1 adds AutoDock Vina docking of the
# CrossDocked molecules (every attempt that built, has a conformer and belongs to a pocket whose reference ligand has one, so up to
# 10,000), which is the Vina column of that table.
#
# Output: $REPRODUCTION_DIR/runs/<kind>/<tag>/ . The script refuses to overwrite it. A run that went through every step has a
# RUN_DONE file, written last, and scripts/reproduce_all.sh reuses only such runs.
#
# Noise. By default there is no seed to set. The layers of the network reset the random generator to a fixed seed when the
# network is built (diffusion_hopping/model/gvp/gvp.py and dropout.py), so a seed set before that point never reaches the
# sampler. Each shard process builds the network before it draws noise, so every run starts from the same noise, and two
# uninterrupted runs of one layout differ through the numerical execution on the GPU. (A default run that is started again after an
# interruption keeps the batches that it saved, and a batch that is missing is drawn from the start of the stream.) The generator
# is consumed batch after batch, so the number of shards, the order of the pockets and the batch size are expected to decide which
# pockets share a draw and which noise they receive.
# To take a separately seeded replicate, pass the evaluator's own option after the tag:
#
#   scripts/run_benchmark.sh pdbbind my_tag --resample_seed 11
#
# Before every sampling batch the evaluator then seeds torch from a hash of that number and the position of the batch (the shard
# layout is part of it), so another number is another sample, and the same number is the same noise for the same layout (shards,
# batch size, batch contents), GPU backend and software. That run does not replay the printed sample. Without the option the noise
# stream is the default one. RUN_RECORD.txt records the shards, the GPU ids, the batch size set here and the extra arguments, which
# come last and can override it.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

if [ "$#" -lt 2 ]; then
    echo "Usage: scripts/run_benchmark.sh <pdbbind|crossdocked> <tag> [extra evaluator arguments ...]" >&2
    exit 2
fi
KIND="$1"; TAG="$2"; shift 2

case "$KIND" in
    pdbbind)
        CKPT="$WEIGHTS_DIR/pretrain_pdbbind/bondhopp_pretrain_pdbbind.pt"
        DATASET=pdbbind_filtered_clean_recovered_allatom8
        MOLS=100 ;;
    crossdocked)
        CKPT="$WEIGHTS_DIR/pretrain_crossdocked/bondhopp_pretrain_crossdocked.pt"
        DATASET=crossdocked_allatom8
        MOLS=100 ;;
    *)
        echo "unknown benchmark: $KIND (expected pdbbind or crossdocked)" >&2
        exit 2 ;;
esac
if [ "$KIND" = pdbbind ] && [ "$DOCK" = 1 ]; then
    echo "DOCK=1 is for the CrossDocked benchmark. The PDBBind table uses QuickVina 2.1, which this repository does not run (ARCHIVE.md)." >&2
    exit 2
fi

require_file "$CKPT" "weights/ is part of the repository. Restore it with: git checkout -- weights"
require_dir "$BONDHOPP_DATA/$DATASET" "The processed $DATASET store is not part of the archive. Build it first (ARCHIVE.md)."
if [ "$KIND" = pdbbind ] && [ "$SKIP_CLASH" != 1 ]; then
    require_dir "$BONDHOPP_RECEPTORS" "The receptor files of the PDBBind test complexes are needed for the clash measurement (ARCHIVE.md). SKIP_CLASH=1 leaves it out."
fi

OUT="$REPRODUCTION_DIR/runs/$KIND/$TAG"
# The tag is claimed by creating its directory in one step: of two launches of the same tag started together, exactly one
# creates it. (Testing for it and then creating it with mkdir -p would let both through.)
mkdir -p "$(dirname "$OUT")"
if ! claim_error=$(mkdir "$OUT" 2>&1); then
    if [ -e "$OUT" ]; then
        echo "$OUT already exists, refusing to overwrite" >&2
    else
        echo "cannot create $OUT: $claim_error" >&2
    fi
    exit 1
fi
mkdir "$OUT/samples"

cd "$REPO_ROOT" || exit 1
export PYTHONPATH="$REPO_ROOT"
EVALUATOR=pipelines/consistency/evaluate_pretrain_testset.py
BATCH_SIZE=64

IFS=, read -r -a GPUS <<< "$BONDHOPP_GPUS"
NSHARDS=${#GPUS[@]}
DOCK_ARGS=()
if [ "$DOCK" = 1 ]; then
    DOCK_ARGS=(--dock --dock_engine vina --dock_nrun 10 --dock_workers "$BONDHOPP_DOCK_WORKERS")
fi

echo "=== $KIND $TAG | $NSHARDS shard(s) on GPU $BONDHOPP_GPUS | weights $CKPT ==="
echo "shards=$NSHARDS gpus=$BONDHOPP_GPUS batch_size=$BATCH_SIZE extra_arguments=\"$*\" weight_file=$CKPT weight_md5=$(md5sum "$CKPT" | cut -d' ' -f1)" > "$OUT/RUN_RECORD.txt"

run_shard () {   # <gpu> <shard index> <extra evaluator arguments ...>
    CUDA_VISIBLE_DEVICES="$1" "$BONDHOPP_PYTHON" -u "$EVALUATOR" \
        --ckpt "$CKPT" --dataset "$DATASET" --data_dir "$BONDHOPP_DATA" --split test \
        --mols_per_pocket "$MOLS" --eval_sampling_steps 100 --horizon 100 --edge_cutoff none,5,5 \
        --save_sdf --batch_size "$BATCH_SIZE" --num_shards "$NSHARDS" --shard "$2" \
        --out_base "$OUT/samples" --exp "$TAG" --num_workers 2 ${DOCK_ARGS[@]+"${DOCK_ARGS[@]}"} "${@:3}"
}

if [ "$NSHARDS" -eq 1 ]; then
    run_shard "${GPUS[0]}" 0 "$@"
else
    # Each shard writes its own log, so that `wait` returns the exit status of the shard itself and not of a filter after it.
    pids=()
    for i in "${!GPUS[@]}"; do
        run_shard "${GPUS[$i]}" "$i" "$@" > "$OUT/shard_$i.log" 2>&1 &
        pids+=($!)
    done
    failed=0
    for i in "${!pids[@]}"; do
        if ! wait "${pids[$i]}"; then
            echo "shard $i failed, see $OUT/shard_$i.log" >&2
            failed=1
        fi
    done
    if [ "$failed" -ne 0 ]; then
        echo "a shard failed: refusing to merge a partial test split" >&2
        exit 1
    fi
    "$BONDHOPP_PYTHON" -u "$EVALUATOR" --merge --ckpt "$CKPT" --out_base "$OUT/samples" --exp "$TAG"
    MERGED="$OUT/samples/$TAG"
    : > "$MERGED/generated.sdf.partial"
    for i in "${!GPUS[@]}"; do
        cat "$MERGED/shard_$i/generated.sdf" >> "$MERGED/generated.sdf.partial"
    done
    mv "$MERGED/generated.sdf.partial" "$MERGED/generated.sdf"
    echo "[merge] concatenated $(grep -c '^\$\$\$\$' "$MERGED/generated.sdf") SDF records in shard order"
    "$BONDHOPP_PYTHON" -u pipelines/reproduce/merged_diversity.py "$MERGED"
fi

if [ "$KIND" = pdbbind ] && [ "$SKIP_CLASH" != 1 ]; then
    "$BONDHOPP_PYTHON" -u pipelines/consistency/measure_pose_clashes.py \
        --run "$OUT/samples/$TAG" --data-root "$BONDHOPP_RECEPTORS" \
        --out "$OUT/clash/$TAG" --label "$KIND $TAG"
fi
echo "finished=$(date -Is) kind=$KIND tag=$TAG" > "$OUT/RUN_DONE.partial"
mv "$OUT/RUN_DONE.partial" "$OUT/RUN_DONE"
echo "[done] $OUT"
