#!/bin/bash
#
# Pretrain the generator on PDBBind. Config: configs/pretrain_pdbbind.yaml, 4 GPUs, global batch 128.
# Needs the processed store $BONDHOPP_DATA/pdbbind_filtered_clean_recovered_allatom8, which the reader builds (ARCHIVE.md).
# Extra arguments go to the trainer, e.g. --max_steps.
#
# Illustrative. The results of the paper are reproduced from the released weights by scripts/reproduce_all.sh, which needs
# none of this. Retraining needs the data named below and the GPUs named in the config, and it does not give the released
# weights back bit for bit: training is not deterministic on a GPU.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$REPO_ROOT" || exit 1
export PYTHONPATH="$REPO_ROOT"
require_dir "$BONDHOPP_DATA/pdbbind_filtered_clean_recovered_allatom8" "The processed PDBBind store is not part of the archive (ARCHIVE.md)."
"$BONDHOPP_PYTHON" pipelines/consistency/pretrain_consistency.py --config configs/pretrain_pdbbind.yaml --experiment_id 55 "$@"
