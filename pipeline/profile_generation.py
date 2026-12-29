"""Independent, label-free distribution diagnostics for the published sample."""

import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import DataStructs
from rdkit.Chem import Descriptors, rdMolDescriptors
from scipy.stats import wasserstein_distance

from web.engine.chem import FP, parse, scaffold
from web.engine.runtime import Engine

from .data import load, sha
from .generate import encode


def describe(strings):
    values = []
    groups = set()
    fps = []
    for key in strings:
        mol, _ = parse(key)
        groups.add(scaffold(mol))
        fps.append(FP.GetFingerprint(mol))
        rings = mol.GetRingInfo().AtomRings()
        values.append(
            [
                mol.GetNumHeavyAtoms(),
                Descriptors.MolWt(mol),
                Descriptors.MolLogP(mol),
                rdMolDescriptors.CalcNumRings(mol),
                max((len(r) for r in rings), default=0),
            ]
        )
    if len(values) < 2:
        raise ValueError("insufficient distinct structures")
    diversity = 1 - sum(
        sum(DataStructs.BulkTanimotoSimilarity(fp, fps[:i])) for i, fp in enumerate(fps) if i
    ) / (len(fps) * (len(fps) - 1) / 2)
    return np.array(values), {
        "n": len(values),
        "distinct_scaffolds": len(groups),
        "pairwise_diversity": diversity,
        "acyclic_fraction": float(np.mean([v[3] == 0 for v in values])),
        "large_ring_fraction": float(np.mean([v[4] > 8 for v in values])),
    }


def profile(data, release):
    engine = Engine(release)
    if sha(data / "audit.json") != engine.meta["audit"]:
        raise ValueError("split mismatch")
    report = engine.report["generation"]
    seed = report["seed"]
    sample, counts = engine.sample(seed, report["attempts"])
    if counts != report["counts"]:
        raise ValueError("generation replay mismatch")
    rows = load(data, "train")
    reference = []
    for idx in np.random.default_rng(seed).permutation(len(rows)):
        s = rows[idx]["smiles"]
        if encode(s)[1]:
            reference.append(s)
        if len(reference) == len(sample):
            break
    if len(reference) != len(sample):
        raise ValueError("not enough unique training structures")
    gen, g = describe(sample)
    ref, r = describe(reference)
    metrics = {}
    for j, name in enumerate(
        ("heavy_atoms", "molecular_weight", "crippen_logp", "rings", "largest_ring")
    ):
        metrics[name] = {
            "generated_median": float(np.median(gen[:, j])),
            "reference_median": float(np.median(ref[:, j])),
            "wasserstein_1": float(wasserstein_distance(gen[:, j], ref[:, j])),
        }
    return {
        "release": engine.meta["id"],
        "seed": seed,
        "generated": g,
        "reference": r,
        "properties": metrics,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("runs/split"))
    cli.add_argument("--release", type=Path, default=Path("web/release"))
    args = cli.parse_args()
    print(json.dumps(profile(args.data, args.release), allow_nan=False, indent=2))
