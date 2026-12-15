"""Re-place an RL reference-ligand arm set into a target pocket's coordinate frame.

This builder takes the arm identities from an existing set and the coordinates from re-docked poses
in the target receptor, verifying that every pose lies within the pocket frame before writing output.

  python build_arm_set_for_pocket.py \
      --source-arms  data/egfr_data/rl_ligands_set \
      --poses-dir    data/egfr_data/autodock_redocking_5cav \
      --receptor     data/egfr_data/protein_5cav/receptor.pdb \
      --out          data/egfr_data/rl_ligands_set_5cav

Writes <out>/<id>.sdf for each arm plus a manifest.csv carrying a provenance header. The build is
all-or-nothing: it stages into <out>.partial and renames, so a refusal leaves no half-set behind.
"""
import argparse
import logging
import math
import shutil
from pathlib import Path

LOG = logging.getLogger(__name__)

POSE_BASENAME = "ligand.sdf"
MANIFEST = "manifest.csv"
# Generous: an arm sits ~9-12 A from the receptor centroid, a wrong frame is hundreds of A away.
DEFAULT_MAX_CENTROID_DISTANCE = 25.0

# Columns measured against the OLD pocket. The arms' identity, potency and size carry over; their
# pose-derived numbers do not.
STALE_COLUMNS = ("vina_docking", "n_clashes")


class OutOfFrameError(ValueError):
    """A re-docked pose is nowhere near the receptor it is supposed to sit in."""


def centroid_of_sdf(path):
    """Mean (x, y, z) of a V2000 SDF's atom block."""
    lines = Path(path).read_text().splitlines()
    n_atoms = int(lines[3][0:3])
    xs = ys = zs = 0.0
    for line in lines[4:4 + n_atoms]:
        xs += float(line[0:10])
        ys += float(line[10:20])
        zs += float(line[20:30])
    return (xs / n_atoms, ys / n_atoms, zs / n_atoms)


def pdb_centroid(path):
    """Mean (x, y, z) of a PDB's ATOM records."""
    xs = ys = zs = 0.0
    n = 0
    with open(path) as fh:
        for line in fh:
            if line.startswith("ATOM"):
                xs += float(line[30:38])
                ys += float(line[38:46])
                zs += float(line[46:54])
                n += 1
    if n == 0:
        raise ValueError(f"no ATOM records in {path}")
    return (xs / n, ys / n, zs / n)


def arm_ids(source_arms):
    ids = sorted(p.stem for p in Path(source_arms).glob("*.sdf"))
    if not ids:
        raise FileNotFoundError(f"no arm SDFs in {source_arms}")
    return ids


def _write_provenance(dst, src_manifest, receptor, poses_dir, n_arms, dmin, dmax):
    """Provenance goes in a SIDECAR, never as `#` lines in the CSV.

    ArmPool reads manifest.csv with csv.DictReader, which takes the first line as the column row --
    a comment header there dies with KeyError: 'id'.
    """
    dst.write_text(
        "# Arm set provenance\n\n"
        f"Identities and labels copied from `{src_manifest}`.\n\n"
        f"Poses re-placed into the frame of `{receptor}`, taken from `{poses_dir}`.\n"
        f"{n_arms} arms; pose centroids {dmin:.1f}-{dmax:.1f} A from the receptor centroid.\n\n"
        "## Stale columns\n\n"
        f"These were measured against the ORIGINAL pocket and do NOT describe this one: "
        f"{', '.join('`' + c + '`' for c in STALE_COLUMNS)}.\n"
        "Identity, SMILES, pIC50, scaffold, cluster and heavy-atom count carry over unchanged.\n"
    )


def build_arm_set(source_arms, poses_dir, receptor, out,
                  max_centroid_distance=DEFAULT_MAX_CENTROID_DISTANCE):
    """Write <out>/<id>.sdf for every arm, taking coordinates from `poses_dir`.

    Raises FileNotFoundError if an arm has no pose and OutOfFrameError if one lands far from the
    receptor. Nothing is written unless every arm passes.
    """
    source_arms, poses_dir = Path(source_arms), Path(poses_dir)
    receptor, out = Path(receptor), Path(out)

    ids = arm_ids(source_arms)
    rec = pdb_centroid(receptor)

    # Validate everything BEFORE writing anything.
    chosen = []
    for arm in ids:
        pose = poses_dir / arm / POSE_BASENAME
        if not pose.is_file():
            raise FileNotFoundError(f"no re-docked pose for arm {arm}: expected {pose}")
        d = math.dist(centroid_of_sdf(pose), rec)
        if d > max_centroid_distance:
            raise OutOfFrameError(
                f"arm {arm}: pose centroid is {d:.1f} A from the centroid of {receptor.name} "
                f"(limit {max_centroid_distance:.1f} A). This is a FRAME mismatch -- the pocket crop "
                "would be empty and the clash term would read zero.")
        chosen.append((arm, pose, d))

    staging = out.with_suffix(out.suffix + ".partial")
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    for arm, pose, _ in chosen:
        shutil.copyfile(pose, staging / f"{arm}.sdf")

    dists = [d for *_, d in chosen]
    src_manifest = source_arms / MANIFEST
    if src_manifest.is_file():
        shutil.copyfile(src_manifest, staging / MANIFEST)
    _write_provenance(staging / "PROVENANCE.md", src_manifest, receptor, poses_dir,
                      len(chosen), min(dists), max(dists))

    if out.exists():
        shutil.rmtree(out)
    staging.rename(out)

    LOG.info("wrote %d arms to %s (centroid distance %.1f-%.1f A)",
             len(chosen), out, min(d for *_, d in chosen), max(d for *_, d in chosen))
    return [arm for arm, *_ in chosen]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source-arms", required=True, help="existing arm set; supplies the ID list and manifest")
    p.add_argument("--poses-dir", required=True, help="re-docking root holding <id>/ligand.sdf")
    p.add_argument("--receptor", required=True, help="receptor PDB defining the target frame")
    p.add_argument("--out", required=True, help="arm set to write")
    p.add_argument("--max-centroid-distance", type=float, default=DEFAULT_MAX_CENTROID_DISTANCE)
    args = p.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ids = build_arm_set(args.source_arms, args.poses_dir, args.receptor, args.out,
                        max_centroid_distance=args.max_centroid_distance)
    LOG.info("arms: %s", ", ".join(ids))


if __name__ == "__main__":
    main()
