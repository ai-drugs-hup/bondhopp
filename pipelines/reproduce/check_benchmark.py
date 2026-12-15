"""Compare freshly sampled benchmark runs with the values printed in the paper.

    python pipelines/reproduce/check_benchmark.py \
        --expected expected_results/turbohopp_pdbbind.csv \
        --run reproduction_output/runs/pdbbind/r1/samples/r1 [--run ...] \
        [--clash reproduction_output/runs/pdbbind/r1/clash/r1 [--clash ...]] \
        [--dock results.tsv] \
        --out reproduction_output/turbohopp_pdbbind_check.csv

--run is a merged evaluator output (summary.json and per_molecule.csv). Each run is taken to be a fresh run of the released
weights (nothing here establishes where its files came from), and K is the number of runs given. Whether the K runs are
independent samples depends on how they were taken, which the log states before the table (see the last paragraph).

The script scores the runs that it is given and does not check what they are: a run of another split or another store would be
scored as it is. scripts/reproduce_all.sh runs pipelines/reproduce/run_identity.py on every run before it calls this script,
and that check accepts a run only if its own summary names the benchmark's dataset and the test split, its pockets and attempts
per pocket, a novelty reference of the printed row's size, the launcher's sampler settings, the resample seed that was asked for,
the weight file in place and, with DOCK=1, the Vina protocol. Runs that are passed to this script by hand have not had that
check. Whatever the call, the Vina column of the CrossDocked row is scored from the first run's docking column only if that run's
own summary records the benchmark's Vina protocol (the engine, the poses and the exhaustiveness). Otherwise the metric is
reported as not computed, with the reason in the log.

The rule. Exact replay depends on the device, the software, the batch layout and the numerical execution on the GPU, so a
fresh value is not expected to equal the printed one exactly. For one metric with printed value p, K run values x_1..x_K with mean m, the metric agrees when

    |m - p|  <=  e + 3 s sqrt(1 + 1/K)

where e is half a unit of the last printed digit (the printed value is rounded) and s is the larger of two spreads of one
run: the analytic one and the empirical standard deviation of x_1..x_K (zero when K = 1). The analytic spread is binomial for
a share (with the (k + 0.5)/(n + 1) correction, so a share of 100 % keeps a spread), SD/sqrt(n) for a mean over molecules,
and the SD across pockets of the pocket means over sqrt(pockets) for the diversity (both aggregations). The factor sqrt(1 + 1/K) accounts for the printed
value itself being one draw: for independent samples the fresh mean and the printed value would each carry noise. The z
column is (m - p) / (s sqrt(1 + 1/K)), reported for every metric whether it agrees or not.

What this does and does not show. A metric passes when the mean of the supplied runs lies within the tolerance above of the
printed value. By default the runs are not independent samples: the sampler starts from the same noise in every run, because
the layers of the network reset the random generator to a fixed seed when the network is built, so a seed set earlier has no
effect, and two runs differ through the numerical execution of the network on the GPU (we did not look for another source).
The factor sqrt(1 + 1/K) and the z column assume
independent samples and are not calibrated for repeats of one noise stream. In our check of this release the analytic spread
was larger than the spread of three repeated runs in every PDBBind metric, so the tolerance was wide relative to the repeat
variation that was observed. The same check found that most of the printed molecules were regenerated (76 to 78 % of the
PDBBind attempts and 94 to 95 % of the CrossDocked attempts gave the same SMILES, 80 to 82 % and 96 % of those valid in both
runs). A pass on such repeats does not show how the values move between independent samples.

Runs taken with the evaluator's --resample_seed (BONDHOPP_RESAMPLE_SEED in scripts/reproduce_all.sh) are different. Each batch
is seeded from a hash of the run's seed and its own position. Runs with distinct seeds are separately seeded replicates, and
they are treated here as independent samples, which is the assumption behind the factor and the z column. The assumption is not
tested: molecules within a pocket are not independent of each other, the original sample's two shards began under the legacy
seeding, and the spread used is the larger of an analytic estimate and an empirical one. Such runs do not replay the printed
sample, although a molecule can still match one of it by chance. A pass then shows that the mean of the runs is within
tolerance of the printed value, and says something about whether the printed value is typical of fresh draws, not that the
printed sample can be replayed. Clash and docking come from the clash summaries and the docking table that were supplied, and
this check does not verify that they belong to those runs. The docking value is that of the first run only, even when every run
was docked. The log says which case applies. With K = 3 the spread between runs
rests on two degrees of freedom.

Exit status: 0 when every expected metric was computed and agrees, 1 when a metric does not agree, 3 when no metric
disagrees but some could not be computed because their input was not given.
"""
import argparse
import csv
import json
import logging
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors
from rdkit.Contrib.SA_Score import sascorer

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from pipelines.consistency.evaluate_pretrain_testset import pocket_pair_distances  # noqa: E402
from pipelines.reproduce.run_identity import docking_mismatches  # noqa: E402

RDLogger.DisableLog("rdApp.*")
logging.basicConfig(level=logging.INFO, format="%(message)s")
log = logging.getLogger("check_benchmark")


def read_run(run: Path):
    """The evaluator's summary and the per-molecule features of one merged run, grouped by pocket."""
    summary = json.loads((run / "summary.json").read_text())["metrics"]
    with open(run / "per_molecule.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    counted = summary.get("n_generated")
    if counted is None or int(counted) != len(rows):
        raise SystemExit(f"{run}: per_molecule.csv has {len(rows)} rows and summary.json counts {counted} attempts, so the table is "
                         "not the one that the summary was computed from")
    pockets = defaultdict(lambda: {"attempts": 0, "valid": 0, "connected": 0, "sa": [], "qed": [], "mols": [], "dock": []})
    for row in rows:
        pocket = pockets[row["pocket"]]
        pocket["attempts"] += 1
        smiles = (row.get("smiles") or "").strip()
        if not smiles:
            continue
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            continue
        pocket["valid"] += 1
        fragments = Chem.GetMolFrags(mol, asMols=True)
        largest = max(fragments, key=lambda m: m.GetNumAtoms())
        pocket["connected"] += int(len(fragments) == 1)
        pocket["sa"].append((10.0 - sascorer.calculateScore(largest)) / 9.0)
        pocket["qed"].append(Descriptors.qed(largest))
        pocket["mols"].append(mol)
        dock = (row.get("dock_dG") or "").strip()
        if dock and dock.lower() != "nan":
            pocket["dock"].append(float(dock))
    return summary, pockets


def read_config(run: Path) -> dict:
    """The settings that the evaluator recorded for a merged run."""
    return json.loads((run / "summary.json").read_text()).get("config") or {}


def share_sigma(hits, totals) -> float:
    """Binomial spread of a pooled share, with the (k + 0.5)/(n + 1) correction."""
    hits, totals = np.array(hits, float), np.array(totals, float)
    n = totals.sum()
    q = (hits.sum() + 0.5) / (n + 1.0)
    return math.sqrt(q * (1 - q) / n)


def mean_sigma(groups) -> float:
    """SD / sqrt(n) of a mean over all molecules."""
    values = np.concatenate([np.array(g, float) for g in groups if len(g)])
    return float(np.std(values, ddof=1)) / math.sqrt(len(values))


def judge(metric, printed, half_unit, values, sigma, k):
    """Apply the rule to one metric. values are the K fresh run values in printed units."""
    mean = float(np.mean(values))
    empirical = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
    spread = max(sigma, empirical)
    factor = math.sqrt(1.0 + 1.0 / k)
    tolerance = half_unit + 3.0 * spread * factor
    z = (mean - printed) / (spread * factor) if spread > 0 else float("inf")
    return {"metric": metric, "printed": printed, "half_unit": half_unit, "values": values, "mean": mean, "K": k,
            "sigma_analytic": sigma, "sigma_empirical": empirical, "tolerance": tolerance, "abs_diff": abs(mean - printed),
            "z": z, "verdict": "PASS" if abs(mean - printed) <= tolerance else "MISMATCH"}


def rms(values) -> float:
    return float(np.sqrt(np.mean(np.square(values))))


def compute(args, expected):
    runs = [read_run(r) for r in args.run]
    k = len(runs)
    out = {}

    def column(key):
        return [[d[key] for d in pockets.values()] for _, pockets in runs]

    # shares of attempts and of valid molecules
    validity = [(100 * sum(v) / sum(a), 100 * share_sigma(v, a)) for v, a in zip(column("valid"), column("attempts"))]
    out["validity"] = ([x[0] for x in validity], rms([x[1] for x in validity]), k, None)
    connectivity = [(100 * sum(c) / sum(v), 100 * share_sigma(c, v)) for c, v in zip(column("connected"), column("valid"))]
    out["connectivity"] = ([x[0] for x in connectivity], rms([x[1] for x in connectivity]), k, None)

    # means over molecules
    for key, label in (("sa", "SA"), ("qed", "QED")):
        per_run = [(float(np.mean(np.concatenate([d[key] for d in pockets.values() if d[key]]))),
                    mean_sigma([d[key] for d in pockets.values()])) for _, pockets in runs]
        out[label] = ([x[0] for x in per_run], rms([x[1] for x in per_run]), k, None)

    # diversity, RDKit topological fingerprint: the within-pocket pair distances of every pocket. The per-pocket value is the
    # mean over pockets of the pocket means (tbl:turbohopp), the pooled value averages all pairs of all pockets together
    # (tbl:crossdocked). For both, the spread of one run is the SD across its pockets of the pocket means over sqrt(pockets).
    perpocket_values, pooled_values, div_sigma = [], [], []
    for _, pockets in runs:
        dists = [pocket_pair_distances(d["mols"]) for d in pockets.values() if len(d["mols"]) > 1]
        pocket_means = [float(np.mean(x)) for x in dists]
        perpocket_values.append(100 * float(np.mean(pocket_means)))
        pooled_values.append(100 * float(np.mean([x for pocket in dists for x in pocket])))
        div_sigma.append(100 * float(np.std(pocket_means, ddof=1)) / math.sqrt(len(pocket_means)))
    out["diversity_rdkit_perpocket"] = (perpocket_values, float(np.mean(div_sigma)), k, None)
    out["diversity_rdkit_pooled"] = (pooled_values, float(np.mean(div_sigma)), k, None)

    # clash rate, one value per --clash directory
    if args.clash:
        rates, sigmas = [], []
        for directory in args.clash:
            generated = json.loads((directory / "summary.json").read_text())["generated"]
            n, rate = generated["n_molecules"], generated["clash_rate_vdw"]
            q = (rate * n + 0.5) / (n + 1.0)
            rates.append(rate)
            sigmas.append(math.sqrt(q * (1 - q) / n))
        out["clash_vdw"] = (rates, rms(sigmas), len(rates), None)

    # docking: a QuickVina results table (status, score), or the evaluator's own dock_dG column, of the first run
    name = next((m for m in expected if m.startswith("dock_")), None)
    if name and args.dock:
        with open(args.dock, newline="") as handle:
            scores = np.array([float(r["score"]) for r in csv.DictReader(handle, delimiter="\t") if r["status"] == "ok"])
        out[name] = ([float(scores.mean())], float(np.std(scores, ddof=1)) / math.sqrt(len(scores)), 1, len(scores))
    elif name == "dock_vina":   # the evaluator's own Vina column; a QuickVina2 value never comes from it
        docked = [d["dock"] for d in runs[0][1].values() if d["dock"]]
        problems = docking_mismatches(read_config(args.run[0])) if docked else []
        if problems:
            # The column holds the energies of whatever engine and protocol docked the molecules. Scoring it under the printed
            # Vina value is only meaningful for the benchmark's Vina protocol, whether or not the call asked for the docking.
            log.info("dock_vina is not scored: the first run's docking column is not from the benchmark's Vina protocol (%s)",
                     "; ".join(problems))
        elif docked:
            out[name] = ([float(np.mean(np.concatenate(docked)))], mean_sigma(docked), 1, sum(len(g) for g in docked))
    return out


def sampling_seeds(runs):
    """The --resample_seed each run was taken with, read from its summary.json. None is the default noise stream, and also what
    a run made before the option existed says."""
    return [json.loads((run / "summary.json").read_text()).get("config", {}).get("resample_seed") for run in runs]


def describe_sampling(seeds):
    """One line for the log: how the runs were sampled, and whether they may be read as independent samples."""
    if all(seed is None for seed in seeds):
        return ("sampling: the default noise stream in every run (no --resample_seed). The runs are repeats of one stream, "
                "not independent samples.")
    if any(seed is None for seed in seeds):
        return f"sampling: runs with and without --resample_seed are mixed ({seeds}). They are not independent samples."
    if len(set(seeds)) < len(seeds):
        return (f"sampling: a resample seed is used more than once ({seeds}). Runs that share a seed and a layout (GPUs and batch size) "
                "draw the same noise and are not independent samples. This line reads only the seed labels of the summaries.")
    return f"sampling: separately seeded replicates, resample seeds {seeds}. They are treated here as independent samples."


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--expected", type=Path, required=True, help="expected_results/<table>.csv: metric,printed,half_unit,...")
    ap.add_argument("--run", type=Path, action="append", required=True)
    ap.add_argument("--clash", type=Path, action="append", default=[])
    ap.add_argument("--dock", type=Path, default=None, help="tab-separated docking table with columns status and score")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    with open(args.expected, newline="") as handle:
        expected = {r["metric"]: r for r in csv.DictReader(handle)}
    measured = compute(args, expected)
    log.info(describe_sampling(sampling_seeds(args.run)))

    results, missing = [], []
    for metric, row in expected.items():
        if metric not in measured:
            missing.append(metric)
            continue
        values, sigma, k, n_scored = measured[metric]
        result = judge(metric, float(row["printed"]), float(row["half_unit"]), values, sigma, k)
        result["n_scored"] = "" if n_scored is None else n_scored
        results.append(result)

    log.info("%-20s %9s %-24s %9s %8s %8s %8s %7s  %s", "metric", "printed", "fresh values", "mean", "sigma", "tol", "|diff|",
             "z", "verdict")
    for r in results:
        log.info("%-20s %9.4g %-24s %9.4g %8.3g %8.3g %8.3g %7.2f  %s", r["metric"], r["printed"],
                 " ".join(f"{v:.4g}" for v in r["values"]), r["mean"], max(r["sigma_analytic"], r["sigma_empirical"]),
                 r["tolerance"], r["abs_diff"], r["z"], r["verdict"])
    for metric in missing:
        log.info("%-20s %9s %-24s  NOT COMPUTED (its input was not given)", metric, expected[metric]["printed"], "")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        fields = ["metric", "printed", "half_unit", "K", "mean", "values", "sigma_analytic", "sigma_empirical", "tolerance",
                  "abs_diff", "z", "verdict", "n_scored"]
        tmp = args.out.with_suffix(".csv.partial")
        with open(tmp, "w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            for r in results:
                writer.writerow({**r, "values": ";".join(f"{v:.6g}" for v in r["values"])})
            for metric in missing:
                writer.writerow({"metric": metric, "printed": expected[metric]["printed"], "verdict": "NOT COMPUTED"})
        tmp.replace(args.out)

    if any(r["verdict"] == "MISMATCH" for r in results):
        return 1
    return 3 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
