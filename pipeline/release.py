"""Evaluate frozen models through the serving code and build an immutable bundle."""

import argparse
import hashlib
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
from rdkit import DataStructs
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from web.engine.chem import FP, fingerprint, parse
from web.engine.runtime import FILES, Engine, signature, support

from .data import dump, load, read, sha


def metrics(y, p, threshold):
    if len(np.unique(y)) != 2:
        raise ValueError("both classes required")
    call = p >= threshold
    prec, rec, _ = precision_recall_curve(y, p)
    indices = np.unique(
        np.linspace(0, len(prec) - 1, 120, dtype=int).tolist()
        + np.flatnonzero(np.diff(rec)).tolist()
    )
    bins = []
    for ids in np.array_split(p.argsort(), min(10, len(y))):
        bins.append([len(ids), float(p[ids].mean()), float(y[ids].mean())])
    return dict(
        ap=float(average_precision_score(y, p)),
        roc_auc=float(roc_auc_score(y, p)),
        brier=float(brier_score_loss(y, p)),
        threshold=threshold,
        precision=float(precision_score(y, call, zero_division=0)),
        recall=float(recall_score(y, call)),
        f1=float(f1_score(y, call)),
        confusion=confusion_matrix(y, call, labels=[0, 1]).tolist(),
        calibration=bins,
        pr=np.c_[rec[indices], prec[indices]].round(5).tolist(),
    )


def bootstrap(y, scores, groups, repeats=500):
    rng = np.random.default_rng(2026)
    _, inv = np.unique(groups, return_inverse=True)
    n = int(inv.max() + 1)
    results = []
    # Resample whole scaffolds, with the same draws for both models.
    for _ in range(repeats):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)[inv]
        if np.unique(y[weights > 0]).size != 2:
            continue
        a, b = [
            average_precision_score(y, scores[name], sample_weight=weights)
            for name in ("morgan", "graph")
        ]
        results.append([a, b, a - b])
    if len(results) < repeats * 0.9:
        raise ValueError("unstable group bootstrap")
    return dict(
        draws=len(results),
        **dict(
            zip(
                ("morgan", "graph", "difference"),
                np.quantile(results, [0.025, 0.975], axis=0).T.tolist(),
                strict=True,
            )
        ),
    )


def reference(data, root):
    train = load(data, "train")
    ids = np.random.default_rng(42).choice(len(train), min(2048, len(train)), replace=False)
    fps = np.stack([fingerprint(parse(train[i]["smiles"])[0]) for i in ids])
    keys = np.stack([np.frombuffer(signature(r["smiles"]), np.uint8) for r in train])
    ref = dict(packed=np.packbits(fps, axis=1), sizes=fps.sum(axis=1), keys=keys)
    np.savez_compressed(root / "reference.npz", **ref)
    sims = [support(ref, fingerprint(parse(r["smiles"])[0])) for r in load(data, "validation")]
    return len(fps), float(np.quantile(sims, 0.05))


def generator_report(engine):
    unique, counts = engine.sample(2026, 512)
    if not unique:
        raise ValueError("generator yielded no eligible molecules")
    fps = [FP.GetFingerprint(parse(s)[0]) for s in unique]
    similarity = sum(
        sum(DataStructs.BulkTanimotoSimilarity(fp, fps[:i])) for i, fp in enumerate(fps) if i
    )
    n = len(fps)
    return dict(
        seed=2026,
        attempts=512,
        accepted=n + counts.get("duplicate", 0),
        unique=n,
        counts=counts,
        diversity=1 - 2 * similarity / (n * (n - 1)) if n > 1 else None,
        unseen_rate=1 - sum(unique.values()) / n,
    )


def evaluate(engine, test):
    output = [engine.score(row["smiles"]) for row in test]
    if any(o["training_match"] for o in output):
        raise ValueError("training structure in test set")
    y = np.array([int(row["y"]) for row in test])
    scores = {
        name: np.array([o["scores"][name]["score"] for o in output])
        for name in engine.meta["models"]
    }
    keep = np.array([not o["abstained"] for o in output])
    report = {
        "n": len(y),
        "positives": int(y.sum()),
        "covered": int(keep.sum()),
        "covered_positives": int(y[keep].sum()),
    }
    for name, p in scores.items():
        threshold = engine.meta["models"][name]["threshold"]
        report[name] = metrics(y, p, threshold)
        report[name]["covered_confusion"] = confusion_matrix(
            y[keep], p[keep] >= threshold, labels=[0, 1]
        ).tolist()
    report["ap_ci"] = bootstrap(y, scores, [row["scaffold"] for row in test])
    return report


def seal(root, report):
    dump(root / "report.json", report)
    dump(root / "manifest.json", {f: sha(root / f) for f in FILES})
    return Engine(root)


def release(data, fit, generation, out):
    if out.exists():
        raise FileExistsError("choose a new destination")
    audit = read(data / "audit.json")
    selection = read(fit / "selection.json")
    generator = read(generation / "generator.json")
    if not selection["audit"] == generator["audit"] == sha(data / "audit.json"):
        raise ValueError("training datasets do not match")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        for name, digest in {
            **selection["weights"],
            "generator": generator["weights"],
        }.items():
            if name not in ("morgan", "graph", "generator"):
                raise ValueError("unsupported model")
            source = (generation if name == "generator" else fit) / f"{name}.npz"
            shutil.copyfile(source, root / source.name)
            if sha(root / source.name) != digest:
                raise ValueError("model digest mismatch")
        size, minimum = reference(data, root)
        version = hashlib.sha256(
            "".join(
                sha(p)
                for p in [
                    data / "audit.json",
                    fit / "selection.json",
                    generation / "generator.json",
                    root / "reference.npz",
                ]
            ).encode()
        ).hexdigest()[:12]
        meta = dict(
            id=version,
            **selection,
            generator=generator,
            rdkit=audit["rdkit"],
            schema=audit["schema"],
            reference_size=size,
            min_similarity=minimum,
        )
        dump(root / "metadata.json", meta)
        report = dict(
            id=version,
            audit=audit,
            primary=selection["primary"],
            models=selection["models"],
            reference_size=size,
            min_similarity=minimum,
            generator_training=generator["corpus"],
        )
        engine = seal(root, report)
        report["generation"] = generator_report(engine)
        report["test"] = evaluate(engine, load(data, "test"))
        seal(root, report)
        os.rename(root, out)
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    for name, default in [
        ("data", "runs/split"),
        ("fit", "runs/fit"),
        ("generation", "runs/generation"),
        ("out", "runs/release"),
    ]:
        cli.add_argument("--" + name, type=Path, default=Path(default))
    report = release(**vars(cli.parse_args()))
    print("Release", report["id"], "primary", report["primary"])
    print("Test AP", {name: report["test"][name]["ap"] for name in report["models"]})
    print("Generation", report["generation"])
