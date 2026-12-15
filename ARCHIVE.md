# Data and Model Weights Archive

The pretrained weights (`weights/`, 93 MB total, stored under `01_model_checkpoints/`), datasets, generated libraries,
docked poses, and 55 µs MD trajectories are hosted in the
[shared Google Drive folder](https://drive.google.com/drive/folders/1vh0Wgt4hMRYRPWGrYxZTEitjstqa-FEu?usp=drive_link)
and will open upon publication.

## Obtaining the files

This repository releases the full source code, configurations, tests, and demo code. Once the
[shared Google Drive folder](https://drive.google.com/drive/folders/1vh0Wgt4hMRYRPWGrYxZTEitjstqa-FEu?usp=drive_link)
opens upon publication, copy `01_model_checkpoints/` into `weights/` at the repository root (which includes
`weights/checksums.md5` listing the MD5 checksum for every weight file) and unpack the data files into `data/`.

## Verification and usage

```bash
scripts/verify_archive.sh              # verifies weights/ against weights/checksums.md5 and loads every weight file
scripts/reproduce_all.sh weights
```

Once the data archive (`data/`) is downloaded, unpack it into the repository root alongside `weights/` and run:

```bash
scripts/reproduce_all.sh weights regressor split
```

`scripts/verify_archive.sh` checks every file against `checksums.md5` and confirms that all six weight files load completely.

## Contents

### Weights

Each model lives at `weights/<name>/bondhopp_<name>.pt` alongside a `provenance.json` recording the source checkpoint name,
source and exported MD5 checksums, tensor and parameter counts, and epoch, step, or round.

All weight files are inference-only exports containing the student network (used in all evaluations) with optimizer states,
training loops, callbacks, and teacher copies stripped. Every exported tensor matches its source checkpoint exactly.

| Folder | Description | Epoch / step / round |
|---|---|---|
| `pretrain_pdbbind` | Generator pretrained on PDBBind (PDBBind benchmark) | epoch 519, step 44,200 |
| `pretrain_crossdocked` | Generator pretrained on CrossDocked2020 (CrossDocked benchmark) | epoch 54, step 42,845 |
| `finetune_egfr5cav` | PDBBind-pretrained generator fine-tuned on EGFR ligands docked into 5CAV | epoch 499, step 12,000 |
| `rl_phase1_round100` | Reinforcement learning, phase 1, round 100 (starting point of phase 2) | round 100 |
| `rl_phase2_round100` | Reinforcement learning, phase 2, round 100 (reported policy) | round 100 |
| `pic50_regressor` | GVP-based pIC50 regressor used as the reinforcement learning reward | epoch 170, step 12,141 |

All five generators share one architecture (250 tensors, 3,356,427 parameters); the regressor has 189 tensors (7,197,394
parameters). Each model corresponds to `configs/<name>.yaml`, with the two round-100 RL policies using `configs/rl_phase1.yaml`
and `configs/rl_phase2.yaml`.

The pocket edge cutoff is not stored in a weight file; all five generators use the loader default `(None, 5, 5)`.
`pipelines/reproduce/check_weights.py` verifies that all 250/250 student tensors load cleanly.

### Data (Google Drive)

The pretrained weights (`01_model_checkpoints/` -> `weights/`), datasets, generated libraries, docked poses, and 55 µs MD
trajectories are hosted in the
[shared Google Drive folder](https://drive.google.com/drive/folders/1vh0Wgt4hMRYRPWGrYxZTEitjstqa-FEu?usp=drive_link)
and will open upon publication.
In the Google Drive folder, the EGFR files (`egfr_chembl/`, `egfr_5cav/`, `applicability_domain/`, and
`splits/egfr5cav_finetune_*.txt`) are located under `02_egfr_bioactivity_splits/`, and `crossdocked_{train,val,test}.txt` are
under `03_crossdocked2020_splits/`. Copy the contents of `02_egfr_bioactivity_splits/` into `data/` and
`03_crossdocked2020_splits/*.txt` into `data/splits/` in the repository root before running `scripts/reproduce_all.sh`:

| Path | Contents |
|---|---|
| `data/egfr_chembl/raw/ml-ready-egfr-regression.csv` | 5,327 EGFR compounds curated from ChEMBL (`CHEMBL203`), with pIC50 and docking score |
| `data/egfr_chembl/clean/{train,test}.csv` | 2,813 compounds retained by label cleaning, split into 2,250 training and 563 held-out validation compounds (`test.csv`, used for early stopping and checkpoint selection) |
| `data/egfr_5cav/receptor/` | Prepared 5CAV receptor structure (chain A) |
| `data/egfr_5cav/receptor_grids/` | AutoDock grid files for 5CAV |
| `data/egfr_5cav/redocked_poses/` | Lowest-energy AutoDock pose (`CHEMBL<id>/ligand.sdf`) for each of the 5,342 EGFR compounds that docked into 5CAV, `redock_summary.csv` (all 5,374 attempts, including reasons for the 32 failures; all 5,327 regression compounds are included), and `RUN_INFO.json` (grid, seed, and 10 runs per compound) |
| `data/splits/crossdocked_{train,val,test}.txt` | Complex identifiers for the CrossDocked2020 splits (99,653 / 300 / 100, one per line, disjoint) |
| `data/splits/egfr5cav_finetune_{train,val,test}.txt` | ChEMBL identifiers for the EGFR 5CAV fine-tuning splits (3,044 / 383 / 374, one per line, disjoint; each corresponds to a pose in `data/egfr_5cav/redocked_poses/`) |
| `data/applicability_domain/train_ecfp4_scaffold_dedup_pic50.pkl` | Applicability-domain reference of 991 scaffold-deduplicated compounds (2,048-bit ECFP4 fingerprints and pIC50) |

PDBBind is not redistributed in this repository: no PDBBind structure, pocket, index file, identifier list, or affinity value
is included. Users obtain PDBBind directly from its official distribution and arrange it as described by
[DiffHopp](https://github.com/jostorge/diffusion-hopping#pdbbind) (`raw/refined-set` and `raw/v2020-other-PL`).

PDBBind complexes are preprocessed following [DiffHopp](https://github.com/jostorge/diffusion-hopping), using the same dataset
class and DiffDock time-split lists (`timesplit_no_lig_overlap`), retaining ligands with QED > 0.3 and residues within 8 Å of
the ligand. Two differences apply relative to DiffHopp: (1) pockets retain all heavy atoms rather than C-alpha atoms only, and
(2) a ligand-sanitization cleaning step (not included in this repository) is applied prior to building the processed store.
Split sizes are listed under [How the data is split](#how-the-data-is-split).

### Licences

| Item | Licence | Basis |
|---|---|---|
| Code (this repository) | MIT | |
| Weights (`weights/`) | CC BY-SA 4.0 | Released under the same share-alike terms as the derived EGFR data |
| Documents and figures (`documents/`) | CC BY 4.0 | Original figures and supporting documents accompanying the manuscript |
| `data/egfr_chembl/*` *(Drive release)* | CC BY-SA 4.0, adapted from ChEMBL (CC BY-SA 3.0) | ChEMBL is CC BY-SA 3.0, which permits upgrading adaptations to 4.0 |
| `data/egfr_5cav/*`, `data/applicability_domain/*` *(Drive release)* | CC BY-SA 4.0 | Derived from ChEMBL compounds and the public PDB `5CAV` structure |
| `data/splits/egfr5cav_finetune_*` *(Drive release)* | CC BY-SA 4.0 | ChEMBL identifiers, matching the EGFR data licence |
| `data/splits/crossdocked_*` *(Drive release)* | CC0 | Identifiers of CrossDocked2020 complexes (CC0) |

Attribution: ChEMBL (https://www.ebi.ac.uk/chembl/), PDBbind (https://www.pdbbind-plus.org.cn/reference), CrossDocked2020
(Francoeur et al., *J. Chem. Inf. Model.* 2020), and the Protein Data Bank (`5CAV`).

## What is not included in the repository

| Item | Notes |
|---|---|
| Processed PDBBind store (`pdbbind_filtered_clean_recovered_allatom8`) | Derived from PDBBind, which cannot be redistributed here; required for the `pdbbind` benchmark part of `scripts/reproduce_all.sh`. |
| Processed CrossDocked2020 store (`crossdocked_allatom8`) | 1.5 GB; required for the `crossdocked` benchmark part of `scripts/reproduce_all.sh`. |
| Receptor files for the 138 PDBBind test complexes | Derived from PDBBind; required only for PDBBind clash scoring (`SKIP_CLASH=1` omits clashes). |
| Processed EGFR fine-tuning store (`pdbbind_egfr5cav_filtered_allatom8`) | Required only for fine-tuning from scratch (`scripts/train_finetune_egfr5cav.sh`). |
| QuickVina 2.1 and the PDBBind docking protocol | See below. |
| Candidate library, docked poses, and molecular dynamics trajectories/inputs | Hosted in the [shared Google Drive folder](https://drive.google.com/drive/folders/1vh0Wgt4hMRYRPWGrYxZTEitjstqa-FEu?usp=drive_link). |

Contact the authors if you need assistance obtaining or building the processed stores.

### Expected processed-store layout

`$BONDHOPP_DATA` (default `data/processed`) holds one directory per dataset following the DiffHopp dataset layout:

```
data/processed/pdbbind_filtered_clean_recovered_allatom8/{raw,processed}
data/processed/crossdocked_allatom8/processed/{train,val,test}.pt
```

`processed/{train,val,test}.pt` store the featurized complexes (each test split is ~2 MB). The evaluator samples every complex
in the test split and uses the training split only to compute novelty. All-atom store builders are included in
`pipelines/consistency/build_allatom_pocket_store.py` and `build_allatom_dataset.py` (verified with
`verify_allatom_dataset.py`). The upstream PDBBind ligand-cleaning script and CrossDocked2020 split-generation script are not
part of this repository.

### QuickVina 2.1 and the PDBBind docking column

The docking column of the PDBBind benchmark uses QuickVina 2.1 with MGLTools preparation, a 20 Å cubic box centered on the
reference ligand, and exhaustiveness 16 on protein-only receptors. This repository does not execute QuickVina 2.1; running it
requires local QuickVina 2.1 and MGLTools installations. To include QuickVina 2.1 scores in `scripts/reproduce_all.sh`, pass a
tab-separated table with columns `status` (`ok` for docked molecules) and `score` via `BONDHOPP_QVINA_RESULTS=<table>`. Without
it, that metric is reported as not computed (exit code `3`).

The Vina column of the CrossDocked comparison uses AutoDock Vina run directly through this repository (`DOCK=1`, up to 10,000
dockings). Docking scores from different engines are on different scales and should never be compared directly.

## How the data is split

| Corpus | Split definition | Train | Validation | Test |
|---|---|---:|---:|---|
| PDBBind (`pdbbind_filtered_clean_recovered_allatom8`) | DiffDock `timesplit_no_lig_overlap` lists (16,379 / 968 / 363), filtered to QED > 0.3 (`diffusion_hopping/data/filter/qed_threshold.py`) and ligand sanitization; all 138 test pockets come from the 363 test entries | 10,807 | 611 | 138 pockets, 100 attempts each |
| CrossDocked2020 (`crossdocked_allatom8`) | Disjoint split lists (`data/splits/crossdocked_{train,val,test}.txt`), verified against the processed splits by `pipelines/consistency/verify_allatom_dataset.py` | 99,653 | 300 | 100 pockets, 100 attempts each |
| EGFR actives (pIC50 regressor) | Random 80/20 split of the 2,813 cleaned compounds (`train_test_split(test_size=0.2, random_state=42)`) saved as `train.csv` and `test.csv` | 2,250 | 563 | none |
| EGFR actives (fine-tuning, `pdbbind_egfr5cav_filtered_allatom8`) | 5,342 redocked poses filtered to QED > 0.3 and cropped to 8 Å pockets (3,801 complexes), split 80/10/10 (`data/splits/egfr5cav_finetune_{train,val,test}.txt`) | 3,044 | 383 | 374 |

The evaluator samples every complex in the test split (138 for PDBBind, 100 for CrossDocked2020) without omitting or adding
pockets.
