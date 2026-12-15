#!/bin/bash
#
# Train the pIC50 regressor. Config: configs/pic50_regressor.yaml.
# Needs the files of the archive: data/egfr_chembl/clean/{train,test}.csv and data/egfr_5cav/redocked_poses. The run is written
# to results/pic50_regressor/exp_<n>/ with n counted up from the runs already there.
#
# Illustrative. The results of the paper are reproduced from the released weights by scripts/reproduce_all.sh, which needs
# none of this. Retraining needs the data named below and the GPUs named in the config, and it does not give the released
# weights back bit for bit: training is not deterministic on a GPU.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"
cd "$REPO_ROOT" || exit 1
export PYTHONPATH="$REPO_ROOT"
require_file "$ARCHIVE_DATA_DIR/egfr_chembl/clean/train.csv" "Copy data/ from the archive into the repository root."
require_dir "$ARCHIVE_DATA_DIR/egfr_5cav/redocked_poses" "Copy data/ from the archive into the repository root."
"$BONDHOPP_PYTHON" pipelines/reward_model/gvp/train_reward_model.py --config configs/pic50_regressor.yaml "$@"
