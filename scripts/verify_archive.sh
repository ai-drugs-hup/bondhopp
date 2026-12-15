#!/bin/bash
#
# Verify the weight files against their checksum manifest, then check that every weight file loads completely.
#
# Usage:
#   scripts/verify_archive.sh [weights_folder]       (default: weights/ in the repository)
#
# The folder holds checksums.md5 and one folder per weight.

set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/config.sh"

ARCHIVE_DIR="${1:-$WEIGHTS_DIR}"
if [ ! -d "$ARCHIVE_DIR" ]; then
    echo "Error: not a directory: $ARCHIVE_DIR" >&2
    exit 1
fi
MANIFEST="$ARCHIVE_DIR/checksums.md5"
if [ ! -f "$MANIFEST" ]; then
    echo "Error: no checksums.md5 in $ARCHIVE_DIR" >&2
    echo "  Point this script at the folder that holds checksums.md5 (weights/ in the repository)." >&2
    exit 1
fi

echo "Verifying $(wc -l < "$MANIFEST") files in $ARCHIVE_DIR"
if ( cd "$ARCHIVE_DIR" && md5sum -c checksums.md5 --quiet ); then
    echo "All checksums match."
else
    echo >&2
    echo "Checksum verification FAILED. Do not use this copy: restore it (git checkout -- weights) or download it again." >&2
    exit 1
fi

echo
echo "Loading every weight file"
cd "$REPO_ROOT" || exit 1
export PYTHONPATH="$REPO_ROOT"
"$BONDHOPP_PYTHON" pipelines/reproduce/check_weights.py --weights_dir "$ARCHIVE_DIR"
