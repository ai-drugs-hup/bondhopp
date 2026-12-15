#!/bin/bash
#
# Fine-tune the PDBBind-pretrained generator on EGFR ligands docked into 5CAV.
# Usage: scripts/train_finetune_egfr5cav.sh <pretrained Lightning checkpoint>
# The checkpoint is the full one of the pretraining run (student, teacher and EMA copy). The released weight holds the student
# only and warm-starts the student, but not the EMA copy (configs/finetune_egfr5cav.yaml).
#
# Illustrative. The results of the paper are reproduced from the released weights by scripts/reproduce_all.sh, which needs
# none of this. Retraining needs the data named below and the GPUs named in the config, and it does not give the released
# weights back bit for bit: training is not deterministic on a GPU.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$REPO_ROOT" || exit 1
export PYTHONPATH="$REPO_ROOT"
if [ "$#" -lt 1 ]; then
    echo "Usage: scripts/train_finetune_egfr5cav.sh <pretrained Lightning checkpoint> [trainer arguments]" >&2
    exit 2
fi
PRETRAINED="$1"; shift
require_file "$PRETRAINED" "Pass the Lightning checkpoint of the PDBBind pretraining run."
require_dir "$BONDHOPP_DATA/pdbbind_egfr5cav_filtered_allatom8" "The processed EGFR fine-tune store is not part of the archive (ARCHIVE.md)."
"$BONDHOPP_PYTHON" pipelines/consistency/finetune_consistency.py --config configs/finetune_egfr5cav.yaml \
    --pretrained_ckpt "$PRETRAINED" --experiment_id 4 "$@"
