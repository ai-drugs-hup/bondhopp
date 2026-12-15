#!/bin/bash
#
# Reinforcement learning, phase 2: gate advantage, 400 rounds, continued from phase 1 at round 100.
# Config: configs/rl_phase2.yaml. The released weight rl_phase2_round100 is this run at round 100, the reported policy. One GPU.
# The starting policy is the released weight rl_phase1_round100, so this stage needs no processed store, only the weights and the data archive.
#
# Illustrative. The results of the paper are reproduced from the released weights by scripts/reproduce_all.sh, which needs
# none of this. Retraining needs the data named below and the GPUs named in the config, and it does not give the released
# weights back bit for bit: training is not deterministic on a GPU.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$REPO_ROOT" || exit 1
export PYTHONPATH="$REPO_ROOT"
require_file "$WEIGHTS_DIR/rl_phase1_round100/bondhopp_rl_phase1_round100.pt" "weights/ is part of the repository. Restore it with: git checkout -- weights"
require_file "$WEIGHTS_DIR/pic50_regressor/bondhopp_pic50_regressor.pt" "weights/ is part of the repository. Restore it with: git checkout -- weights"
require_file "$ARCHIVE_DATA_DIR/egfr_5cav/receptor/receptor.pdb" "Copy data/ from the archive into the repository root."
if [ ! -d "$ARCHIVE_DATA_DIR/egfr_5cav/rl_ligands_set_5cav" ]; then
    "$REPO_ROOT/scripts/prepare_rl_arms.sh"
fi
"$BONDHOPP_PYTHON" pipelines/reinforcement_learning/rl_denovo_train.py --config configs/rl_phase2.yaml --experiment_id 23 "$@"
