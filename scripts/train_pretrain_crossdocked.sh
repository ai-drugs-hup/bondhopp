#!/bin/bash
#
# Pretrain the generator on CrossDocked2020. Config: configs/pretrain_crossdocked.yaml, 4 GPUs, global
# batch 32 with 4 accumulated micro-batches.
# Needs the processed store $BONDHOPP_DATA/crossdocked_allatom8, which the reader builds (ARCHIVE.md).
#
# Illustrative. The results of the paper are reproduced from the released weights by scripts/reproduce_all.sh, which needs
# none of this. Retraining needs the data named below and the GPUs named in the config, and it does not give the released
# weights back bit for bit: training is not deterministic on a GPU.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$REPO_ROOT" || exit 1
export PYTHONPATH="$REPO_ROOT"
require_dir "$BONDHOPP_DATA/crossdocked_allatom8" "The processed CrossDocked store is not part of the archive (ARCHIVE.md)."
"$BONDHOPP_PYTHON" pipelines/consistency/pretrain_consistency.py --config configs/pretrain_crossdocked.yaml --experiment_id 61 "$@"
