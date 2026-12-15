#!/bin/bash
#
# Assemble the 24 reference ligands that the RL trainer places in the 5CAV pocket, from the redocked poses of the archive.
#
# The trainer conditions on the pocket through reference ligands that sit in it, and its donor complex is the largest of them.
# configs/rl_arm_ligands.txt lists the 24 (ChEMBL identifiers). Each is the pose data/egfr_5cav/redocked_poses/<id>/ligand.sdf,
# copied under the name <id>.sdf into data/egfr_5cav/rl_ligands_set_5cav, which is what configs/rl_phase1.yaml and
# configs/rl_phase2.yaml name as arms_dir.
#
# Usage: scripts/prepare_rl_arms.sh
# Refuses to overwrite an existing folder.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

LIST="$REPO_ROOT/configs/rl_arm_ligands.txt"
POSES="$ARCHIVE_DATA_DIR/egfr_5cav/redocked_poses"
OUT="$ARCHIVE_DATA_DIR/egfr_5cav/rl_ligands_set_5cav"
require_file "$LIST" "configs/rl_arm_ligands.txt is part of this repository."
require_dir "$POSES" "Copy data/ from the archive into the repository root (ARCHIVE.md)."
if [ -e "$OUT" ]; then
    echo "$OUT already exists, refusing to overwrite" >&2
    exit 1
fi

mkdir -p "$OUT.partial"
n=0
while read -r id; do
    require_file "$POSES/$id/ligand.sdf" "The pose of $id is missing from the archive."
    cp "$POSES/$id/ligand.sdf" "$OUT.partial/$id.sdf"
    n=$((n + 1))
done < "$LIST"
mv "$OUT.partial" "$OUT"
echo "wrote $n reference ligands to $OUT"
