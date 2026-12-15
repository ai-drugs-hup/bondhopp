# AGENTS.md

Orientation for AI coding agents and new contributors. Read this before changing anything.

## What this repository is

BondHopp is a pocket-conditioned 3D molecular generator for structure-based drug design. A
**joint atom and bond consistency model** generates a ligand's 3D coordinates and its bond graph
together, inside a protein pocket, in a few sampling steps. Bonds are part of the generated state,
not assigned afterwards from coordinates. The applied case study is EGFR inhibitor design against
the 5CAV structure.

The repository holds the code, the configurations of the six released models, and the scripts that
reproduce the paper's results from the released weights. Model weights (`weights/`) and data are
distributed separately via the Google Drive archive (opening upon publication; see `ARCHIVE.md`). The
reproduction path is inference from the released weights. Retraining is illustrative.

## Training pipeline

| Stage | What happens | Where |
|---|---|---|
| 1. Pretrain | Consistency model trained on pocket-ligand complexes, either PDBBind or CrossDocked2020 | `pipelines/consistency/pretrain_consistency.py` |
| 2. Reward model | GVP-based regressor predicting pIC50 for EGFR, trained on ChEMBL-derived labels | `pipelines/reward_model/gvp/`, `reward_model/` |
| 3. Fine-tune | Pretrained generator adapted to EGFR ligands in the 5CAV pocket | `pipelines/consistency/finetune_consistency.py` |
| 4. RL | Policy optimised against the regressor, in two phases that differ only in the advantage function | `pipelines/reinforcement_learning/rl_denovo_train.py` |
| 5. Evaluate | Validity, connectivity, docking, diversity, novelty | `pipelines/consistency/evaluate_pretrain_testset.py`, `pipelines/reinforcement_learning/eval_rl_policies.py` |

`pipelines/consistency/train_rlcm.py` is the older docking-reward trainer. It stays because the
checkpoint loader `build_consistency_student_from_checkpoint` lives in it, and every evaluation
loads weights through that function.

The two RL phases use the same regressor. Phase one uses the `size_std` advantage: the reward of
a molecule becomes a z-score among molecules of the same atom count. Phase two starts from the
phase-one policy at round 100 and uses the `gate` advantage: the z-score is taken per atom count
among the molecules inside the applicability-domain gate only, valid molecules outside it get
`-adv_ood`, invalid ones `-adv_invalid`, and the advantages are centred on the batch. A round with
nothing inside the gate carries no signal.

Predicted pIC50 is the quantity RL raises. Report it as the reward model's prediction, never as a
measured potency, and report docking, diversity, novelty and drug-likeness beside it. The released
RL configs use `clash_frame: legacy` to match the published runs (`clash_frame: crystal` enables
crystal-frame clash scoring).

## Layout

```
consistency/                 consistency model core (training and sampling)
diffusion_hopping/           model and data backbone inherited from DiffHopp, upstream credit kept
reward_model/                pIC50 regressor (model, data utilities, training loop)
utils/                       shared helpers, docking backends, RL training utilities
pipelines/
  consistency/               pretrain, fine-tune, evaluate, all-atom store builders
  reinforcement_learning/    de-novo RL, reward, applicability domain, size pools, policy evaluator
  reward_model/              regressor training and evaluation, label cleaning
  data/                      redocking and dataset preparation
  reproduce/                 the checks behind scripts/reproduce_all.sh
configs/                     the six released configurations only, not the configurations of other runs
demo/                        interactive Colab notebook (`BondHopp_demo.ipynb`) and helper module
expected_results/            the printed values that the reproduction compares with
scripts/                     shell launchers and the reproduction entry point, shell only
tests/                       pytest suite, needs neither data nor a GPU
documents/                   supporting information and other documents that accompany the paper
```

Python lives in the packages and `pipelines/`. `scripts/` holds shell only. `documents/` holds
final documents only (see its `README.md`), never drafts or working notes. The manuscript's figure
generators and external baselines are not part of this repository.

## Environment

```bash
conda env create -f environment.yml
conda activate bondhopp
```

- Install extra packages with `pip install -c constraints.txt <package>`. The environment is a
  **numpy 1.x island**. An unconstrained install pulls numpy 2.x and breaks scipy and pandas at
  runtime through the C ABI.
- Blackwell GPUs (sm_120) need torch 2.7.0+cu128. Do not downgrade it.
- Docking binaries are resolved, not hardcoded. Go through `utils/docking_backends.py` and override
  with `AUTODOCK_GPU_BIN`, `AUTOGRID4_BIN` or `BONDHOPP_TOOLS`. Do not reintroduce GNINA, and do not
  compare kcal/mol between different docking engines.
- Scratch space for OpenBabel and reduce conversions is set with `BONDHOPP_TMP`.

Run the tests with `pytest tests/` before and after any change. With the archive in place,
`scripts/reproduce_all.sh weights regressor split` takes minutes on a CPU and checks the weights, the
regressor and the data split against the committed reference values.

## Conventions

- **Run names** are `exp_<N>_...`, built by the trainers from `--experiment_id`. One run, one output
  directory. Arms and seeds are told apart by name, never by nesting directories.
- **Seeds**: set the seed and write it beside the output. The layers of the GVP network reset torch's random generator to 42
  whenever one is built, so a torch seed set before a network is built does not reach the random numbers drawn after it.
  By default the evaluator therefore draws the same noise in every uninterrupted run of one layout. `--resample_seed N` of
  `pipelines/consistency/evaluate_pretrain_testset.py` seeds torch before every sampling batch from a hash of N and the
  batch's position, which gives separately seeded replicates (README.md). A new random consumer in the sampling path must keep to
  that: seed it per batch, never once at process start.
- **Paths** come from a config or the environment, or resolve from the repository root with
  `Path(__file__).resolve().parents[1]`. Never write an absolute path or a `/home/...` literal.
- **Outputs** go outside the repository's tracked tree (`results/` and `reproduction_output/` are
  ignored). Write `<out>.partial` and rename it when complete, so an interrupted run never leaves
  something that looks finished. One writer per file.
- **Generative training stops on connectivity and generated bond lengths, not on reconstruction
  loss.** Reconstruction loss keeps improving while sample quality decays.
- **Same-pipeline comparisons only.** A baseline compared to our model must go through the same
  preparation, sampling and metric code.
- `logging`, not `print`, in anything that runs unattended. No bare `except:`. An
  `except Exception` must re-raise or return an error the caller checks. The inherited
  `diffusion_hopping/` code keeps its upstream style, including a few bare `except:`.
- Shell scripts start with `set -euo pipefail`. Heredocs stay quoted (`<<'EOF'`).

## Reproduction rules

- `expected_results/` holds the values printed in the paper. Never edit it to make a check pass.
  If a printed value changes, change it there, in the paper and in the released tables together.
- Exact replay depends on the device, the software, the batch layout and the numerical execution on the GPU, so a fresh value
  is not expected to equal the printed one exactly. The benchmark checks apply the rule stated in the header of
  `pipelines/reproduce/check_benchmark.py`. Do not loosen it after seeing a result. Runs with `--resample_seed` do not replay
  the printed sample and answer a different question (is the printed value typical of fresh draws), so report which kind of
  run a result comes from.
- `scripts/reproduce_all.sh` scores a run, whether it found it or has just launched it, only if the run has a `RUN_DONE` file and
  `pipelines/reproduce/run_identity.py` accepts its summary for this call: the benchmark's dataset and test split, its pockets and
  attempts per pocket (no `--limit_pockets`), the size of the novelty reference, the launcher's sampler settings and sigma schedule,
  the resample seed, the weight md5 when a weight file is in place, and with `DOCK=1` the Vina protocol. A setting that the summary
  does not record is a mismatch. `check_benchmark.py` scores the Vina column only from a first run whose summary records that
  protocol, whatever `DOCK` says. The check reads the summary only and does not reopen the store. The values it pins are a table in
  `run_identity.py`, and `tests/test_run_identity.py` ties them to `scripts/run_benchmark.sh` and to the evaluator's defaults, so
  change them together. Never create `RUN_DONE` by hand to get a run accepted: it is the launcher's statement that every step ran.
  A run that is refused is moved away, not edited.
- The released weights are inference-only. A change to sampling, featurisation or a loss changes
  what a released checkpoint means. Say so in the commit message, and run
  `pipelines/reproduce/check_weights.py` before trusting a change: the loader loads with
  `strict=False` and reports a partial load only in the line `Loaded N/M student tensors`.
- The configurations in `configs/` describe the released models. Do not add the configuration of a
  run that produced no released weight.

## What must never be committed

- Training checkpoints (`*.ckpt`), datasets, `lightning_logs/`, `__pycache__/`, run outputs, the archive.
- PDBBind structures, pockets, index files or affinity values. PDBBind is distributed under its own
  terms and none of it belongs in this repository.
- Credentials, tokens, cluster paths, usernames.

## Changing the code

- Keep a change to what the task needs. Do not reformat or refactor neighbouring code.
- Keep the upstream copyright notices in `diffusion_hopping/` and `NOTICE.md`.
- Add or update a test for any behaviour you change.

## Licence

Code is MIT, see `LICENSE`. The weights (`weights/`, CC BY-SA 4.0, `weights/LICENSES.md`), the documents (`documents/`, CC BY 4.0), and the data carry their own licences, listed in `ARCHIVE.md`.
