#!/bin/bash
# Shared configuration. Override any of these in your shell before running a script, e.g.
#   export BONDHOPP_PYTHON=/opt/conda/envs/bondhopp/bin/python
#   export BONDHOPP_DATA=/data/bondhopp/processed
#   export BONDHOPP_GPUS=0,1
#
# Nothing here is machine-specific; every default is relative to the repository root.

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# Python of the conda environment built from environment.yml.
: "${BONDHOPP_PYTHON:=python}"

# --- weights/ is part of the repository; data/ comes from the external data archive (ARCHIVE.md), copied into the repository root ---
: "${WEIGHTS_DIR:=$REPO_ROOT/weights}"
: "${ARCHIVE_DATA_DIR:=$REPO_ROOT/data}"

# --- Not in the archive: the processed benchmark stores, which the reader builds (ARCHIVE.md) ---
#   $BONDHOPP_DATA/pdbbind_filtered_clean_recovered_allatom8   the PDBBind benchmark, 138 test pockets
#   $BONDHOPP_DATA/crossdocked_allatom8                        the CrossDocked2020 benchmark, 100 test pockets
: "${BONDHOPP_DATA:=$REPO_ROOT/data/processed}"
# Receptor files of the PDBBind test complexes, read by the clash measurement.
: "${BONDHOPP_RECEPTORS:=$REPO_ROOT/data/pretrain_generative}"

# --- How the benchmarks run ---
# Comma-separated GPU ids. The test pockets are split over them, one process each. The split decides which noise reaches which
# pocket (see scripts/run_benchmark.sh), so it is part of what is sampled.
: "${BONDHOPP_GPUS:=0}"
# Runs per benchmark (K in the acceptance rule of pipelines/reproduce/check_benchmark.py), 1 to 999 written in plain decimal
# (no sign and no leading zero, so 8 and not 08 and not +8). By default the
# runs are not independent samples: every run starts from the same noise and uninterrupted runs of one layout differ through GPU
# arithmetic (see scripts/run_benchmark.sh).
: "${BONDHOPP_RUNS:=1}"
if [[ ! "$BONDHOPP_RUNS" =~ ^[1-9][0-9]{0,2}$ ]]; then
    echo "Error: BONDHOPP_RUNS must be a whole number from 1 to 999 in plain decimal (no sign, no leading zero), not '$BONDHOPP_RUNS'" >&2
    exit 2
fi
# Optional, a non-negative integer of at most 15 digits, read as decimal, used by scripts/reproduce_all.sh (a direct call of
# scripts/run_benchmark.sh takes --resample_seed after the tag instead): take separately seeded replicates. Run k of a benchmark
# is then taken with the evaluator's --resample_seed <this value + k - 1>, and none of them replays the printed sample. Unset
# keeps the default. Zero is a valid seed. A finished run is reused only when it was made with the seed that this call asks for.
: "${BONDHOPP_RESAMPLE_SEED:=}"
if [ -n "$BONDHOPP_RESAMPLE_SEED" ] && [[ ! "$BONDHOPP_RESAMPLE_SEED" =~ ^[0-9]{1,15}$ ]]; then
    echo "Error: BONDHOPP_RESAMPLE_SEED must be a non-negative integer of at most 15 digits, not '$BONDHOPP_RESAMPLE_SEED'" >&2
    exit 2
fi
# Set to 1 to dock the CrossDocked molecules with AutoDock Vina (every attempt that built, has a conformer and belongs to a pocket
# whose reference ligand has one, so up to 10 000; hours of CPU time). The check scores the Vina column from the first run's
# docking column only when that run's summary records the benchmark's Vina protocol, which is the protocol that this runs.
: "${DOCK:=0}"
: "${BONDHOPP_DOCK_WORKERS:=4}"
# Set to 1 to leave out the clash measurement of the PDBBind benchmark.
: "${SKIP_CLASH:=0}"
# Optional: the tab-separated QuickVina 2.1 results of the PDBBind sample (columns status and score), which this repository
# does not produce (ARCHIVE.md). Without it that one metric is reported as not computed.
: "${BONDHOPP_QVINA_RESULTS:=}"

# --- Outputs ---
: "${RESULTS_DIR:=$REPO_ROOT/results}"                  # training outputs
: "${REPRODUCTION_DIR:=$REPO_ROOT/reproduction_output}" # everything the reproduction scripts write
: "${EXPECTED_DIR:=$REPO_ROOT/expected_results}"

export PYTHONWARNINGS="${PYTHONWARNINGS:-ignore::DeprecationWarning}"
export RDKIT_DEPRECATION_WARNING=0

require_dir() {
    if [ ! -d "$1" ]; then
        echo "Error: directory not found: $1" >&2
        echo "  $2" >&2
        exit 1
    fi
}

require_file() {
    if [ ! -f "$1" ]; then
        echo "Error: file not found: $1" >&2
        echo "  $2" >&2
        exit 1
    fi
}
