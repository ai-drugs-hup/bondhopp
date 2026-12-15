# BondHopp: Pocket-Conditioned Joint Atom and Bond Consistency Models for 3D Ligand Design

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ai-drugs-hup/bondhopp/blob/main/demo/BondHopp_demo.ipynb)

Official code repository for the **BondHopp** manuscript submitted to the *Journal of Chemical Information and Modeling* (JCIM), 2026 (Nguyen et al.). BondHopp is a pocket-conditioned 3D molecular generator for
structure-based drug design based on a joint atom–bond consistency model that generates a ligand's 3D coordinates and bond
graph simultaneously inside a protein pocket in few sampling steps. Rather than assigning bonds post-hoc from coordinates,
bond orders are generated directly as part of the model state. In the EGFR case study (PDB: `5CAV`), the generator is
pretrained on general protein–ligand complexes, fine-tuned on EGFR ligands, and steered via reinforcement learning against
a pIC50 regressor.

This repository contains the full source code, model configurations, reproduction scripts, tests, and demo code. The
pretrained weights (`weights/`), datasets, generated libraries, docked poses, and 55 µs MD trajectories on
[Google Drive](https://drive.google.com/drive/folders/1vh0Wgt4hMRYRPWGrYxZTEitjstqa-FEu?usp=drive_link) will open upon
publication (see [ARCHIVE.md](ARCHIVE.md)).

![BondHopp overview: a joint atom-bond consistency model pretrained on general pockets, fine-tuned on the EGFR 5CAV pocket, and steered by reinforcement learning with a pIC50 regressor and a domain gate, showing a generated 3D ligand inside the full EGFR 5CAV pocket with a zoomed-in view of its key pocket contacts including Met793.](documents/figures/toc-graphic.png)

## What is released

This code release provides the complete training, fine-tuning, reinforcement learning, evaluation, and demo codebase together
with the six model configurations in `configs/`. The corresponding six inference-only weight files (`weights/`, 93 MB total;
hosted under `01_model_checkpoints/` in the Google Drive archive) will open upon publication:

| Weight (`weights/<name>/`) | Configuration | Description |
|---|---|---|
| `pretrain_pdbbind` | `configs/pretrain_pdbbind.yaml` | Generator pretrained on PDBBind (PDBBind benchmark) |
| `pretrain_crossdocked` | `configs/pretrain_crossdocked.yaml` | Generator pretrained on CrossDocked2020 (CrossDocked benchmark) |
| `finetune_egfr5cav` | `configs/finetune_egfr5cav.yaml` | PDBBind-pretrained generator fine-tuned on EGFR ligands in the 5CAV pocket |
| `rl_phase1_round100` | `configs/rl_phase1.yaml` | Reinforcement learning policy, phase 1, round 100 |
| `rl_phase2_round100` | `configs/rl_phase2.yaml` | Reinforcement learning policy, phase 2, round 100 (reported policy) |
| `pic50_regressor` | `configs/pic50_regressor.yaml` | GVP-based pIC50 regressor used as the reinforcement learning reward |

Each configuration file in `configs/` records the architecture and training hyperparameters of its corresponding released model.

## Try it in Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ai-drugs-hup/bondhopp/blob/main/demo/BondHopp_demo.ipynb)

`demo/BondHopp_demo.ipynb` clones this repository, loads a released generator, and samples ligands directly into any protein
pocket specified by its PDB ID, providing 2D/3D visualizations and an animation of each ligand assembling from noise. The
settings cell selects among four released generators. A GPU runtime is recommended. *(Requires the `weights/` archive,
which will open upon publication.)*

## Reproducing the published results

To verify the published metrics without retraining, load, sample from, and score the released weights directly:

```bash
git clone https://github.com/ai-drugs-hup/bondhopp.git && cd bondhopp
conda env create -f environment.yml && conda activate bondhopp

# Once the pretrained weights (01_model_checkpoints/ -> weights/) are downloaded from the archive:
scripts/verify_archive.sh

scripts/reproduce_all.sh weights                     # seconds on CPU; requires weights/ only
# Once the data archive (data/) is downloaded and placed in the repository root:
scripts/reproduce_all.sh regressor split             # minutes on CPU; requires data/
scripts/reproduce_all.sh pdbbind crossdocked         # GPU + processed stores (ARCHIVE.md); pass SKIP_CLASH=1 if PDBBind receptors are absent
```

`scripts/reproduce_all.sh` accepts any subset of the five parts below (or runs all five when called with no arguments). Each
part runs independently and writes its outputs to `reproduction_output/`. Exit codes indicate the outcome: `0` if every part
succeeded and matched the reference values, `1` if a part failed or disagreed, and `3` if no metric disagreed but one or more
metrics were skipped because external inputs were not supplied.

| Part | What it checks | Requirements |
|---|---|---|
| `weights` | MD5 checksums, provenance metadata, and complete parameter loading for all six weight files | `weights/` |
| `regressor` | Scores the pIC50 regressor on its 563 held-out compounds and checks MSE, RMSE, R², and Spearman against `expected_results/regressor.csv` | `weights/`, `data/` |
| `split` | Replays label cleaning and the 80/20 split from the raw ChEMBL table and compares row-by-row against `train.csv` and `test.csv` | `data/` |
| `pdbbind` | Samples the 138 PDBBind test pockets (100 attempts each, `BONDHOPP_RUNS` runs) and checks seven metrics against the reference table | GPU, processed PDBBind store |
| `crossdocked` | Samples the 100 CrossDocked2020 test pockets (100 attempts each) and checks six metrics against the reference table | GPU, processed CrossDocked store |

Runtime options are controlled via environment variables defined in `scripts/config.sh`: `BONDHOPP_GPUS` (comma-separated GPU
IDs for pocket sharding), `BONDHOPP_RUNS` (runs per benchmark, 1–999, default `1`), `BONDHOPP_RESAMPLE_SEED` (separately
seeded replicates), `BONDHOPP_DATA`, `BONDHOPP_RECEPTORS` (PDBBind receptor files for clash scoring unless `SKIP_CLASH=1`),
`DOCK=1` (AutoDock Vina docking for CrossDocked, up to 10,000 ligands), `BONDHOPP_DOCK_WORKERS`, `SKIP_CLASH=1`, and
`BONDHOPP_QVINA_RESULTS`.

### Weight verification

`pipelines/reproduce/check_weights.py` verifies each weight file's MD5 checksum, provenance metadata, and complete parameter
loading (250/250 student tensors for every generator; strict load for the regressor). Because the pocket edge cutoff is not
stored inside a weight file, all five generators use `(None, 5, 5)`, which `scripts/run_benchmark.sh` passes explicitly.

## Training

The training launchers in `scripts/` document the end-to-end training procedure for all released models:
`train_pretrain_pdbbind.sh`, `train_pretrain_crossdocked.sh`, `train_finetune_egfr5cav.sh`, `train_pic50_regressor.sh`,
`train_rl_phase1.sh`, and `train_rl_phase2.sh`. Retraining requires the processed dataset stores or data archive files
referenced in each script; because GPU training is non-deterministic, retrained models will not reproduce the released weights
bit-for-bit. The phase 2 RL launcher starts from the released phase 1 weight (`weights/rl_phase1_round100/`), and both RL
launchers assemble the 24 reference ligands for the 5CAV pocket from the redocked poses via `scripts/prepare_rl_arms.sh`.

The released pretraining and fine-tuning configurations use 4 GPUs with an effective batch size of 128. On smaller or
single-GPU machines, reduce `batch_size` and `devices` (and adjust `accumulate_grad_batches`) in a copy of the YAML file.

The regressor's `test.csv` (563 compounds) is the held-out validation split used for early stopping and checkpoint selection.
In the released RL configurations, `clash_frame: legacy` reproduces the published training setup; set `clash_frame: crystal`
to score ligand–protein clashes in the crystal coordinate frame.

## Repository layout

```
configs/                   the six released model configurations and the 24 RL pocket reference ligands
demo/                      interactive Colab notebook and helper module
consistency/               consistency model core: network, training, and sampling
diffusion_hopping/         model and data backbone derived from DiffHopp
reward_model/              pIC50 regressor: model, data utilities, and training loop
utils/                     shared helpers, docking backends, and RL training utilities
pipelines/
  consistency/             pretraining, fine-tuning, evaluation, and all-atom store builders
  reinforcement_learning/  de-novo RL, reward, applicability domain, and policy evaluation
  reward_model/            regressor training, evaluation, and label cleaning
  data/                    redocking and dataset preparation
  reproduce/               verification scripts behind scripts/reproduce_all.sh
scripts/                   shell launchers; paths and defaults in config.sh
expected_results/          reference values compared by scripts/reproduce_all.sh
tests/                     pytest suite (runs on CPU without data)
documents/                 figures and supporting documents accompanying the manuscript
```

## Installation

```bash
conda env create -f environment.yml
conda activate bondhopp
pytest tests/
```

`environment.yml` uses `conda-forge` and `bioconda` only. Recent Conda releases may refuse to solve if the Anaconda `defaults`
channel is configured without accepted terms of service; using Miniforge (which configures `conda-forge` by default) or
removing `defaults` from `.condarc` avoids this.

This environment requires NumPy 1.x. Install any additional packages with `pip install -c constraints.txt <package>` so that
NumPy 2.x builds of SciPy or pandas are not pulled in. Blackwell GPUs (`sm_120`) require PyTorch `2.7.0` with CUDA `12.8`.
`env-freeze.txt` records the exact package versions of a tested environment for reference.

Docking binaries are resolved dynamically through `utils/docking_backends.py` and can be overridden with `AUTODOCK_GPU_BIN`,
`AUTOGRID4_BIN`, or `BONDHOPP_TOOLS`.

## Contact

For questions regarding the code, weights, or datasets:
- Dr. Do Thi Mai Dung: dungdtm@hup.edu.vn
- Cong Nguyen: cong.nt3@vinuni.edu.vn or congnguyen.research@outlook.com

## Citation

If you use BondHopp in your research, please cite this repository (see also [CITATION.cff](CITATION.cff)):

```bibtex
@software{nguyen_2026_bondhopp,
  author       = {Nguyen, Thanh Cong and Le, Thi Dung and Truong, Duc Toan and Phan, Chi M. and Do, Thi Mai Dung},
  title        = {BondHopp: Pocket-Conditioned Joint Atom and Bond Consistency Models for 3D Ligand Design},
  year         = 2026,
  url          = {https://github.com/ai-drugs-hup/bondhopp}
}
```

## Licences

The code is released under the MIT licence (`LICENSE`), the weights in `weights/` under CC BY-SA 4.0 (`weights/LICENSES.md`),
and the figures and documents in `documents/` under CC BY 4.0.

## Acknowledgements

The model and data backbone derive from [DiffHopp](https://github.com/jostorge/diffusion-hopping) and the consistency
formulation from [TurboHopp](https://github.com/orgw/TurboHopp), both under the MIT licence. Third-party copyright notices
are included in [NOTICE.md](NOTICE.md).
