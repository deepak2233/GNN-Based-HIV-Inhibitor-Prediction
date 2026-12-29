"""Produce a reproducible split manifest. No reuse of serialized graph objects."""

import argparse
import csv
import hashlib
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from rdkit import rdBase

from web.engine.chem import SCHEMA, Invalid, parse, scaffold

PARTS = ("train", "validation", "calibration", "test")
ROLES = ("train",) * 7 + PARTS[1:]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n")


def read(path):
    return json.loads(Path(path).read_text())


def assign(group, count, total, seed):
    # Keep dominant groups in train, then use label-blind, seeded allocation.
    if count > 0.05 * total:
        return "train"
    key = hashlib.sha256(f"{seed}|{group}".encode()).digest()
    return ROLES[int.from_bytes(key[:8], "big") % 10]


def curate(path):
    groups = defaultdict(list)
    rejected = []
    raw = Counter()
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = csv.DictReader(f, strict=True)
        fields = rows.fieldnames or []
        if len(fields) != len(set(fields)) or not {"smiles", "HIV_active"} <= set(fields):
            raise ValueError("expected unique headers including smiles and HIV_active")
        for line, row in enumerate(rows, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError(f"malformed CSV record {line}")
            label = row["HIV_active"]
            if label not in ("0", "1") or (
                "activity" in row
                and {"CA": "1", "CM": "1", "CI": "0"}.get(row["activity"]) != label
            ):
                raise ValueError(f"invalid label or activity mismatch at record {line}")
            raw[label] += 1
            try:
                mol, key = parse(row["smiles"])
                group = scaffold(mol)
            except Invalid as exc:
                rejected.append((line, str(exc)))
                continue
            groups[key].append((line, int(label), group))
    data = []
    for key, items in sorted(groups.items()):
        if len({v[1] for v in items}) > 1:
            rejected.extend((i, "conflicting_labels") for i, _, _ in items)
        else:
            data.append((key, *items[0]))
            rejected.extend((i, "duplicate") for i, _, _ in items[1:])
    return data, sorted(rejected), raw


def prepare(path, out, seed):
    path, out = Path(path), Path(out)
    if out.exists():
        raise FileExistsError(f"refusing to overwrite {out}")
    digest = sha(path)
    data, rejected, raw = curate(path)
    if digest != sha(path):
        raise ValueError("source changed during read")
    counts = Counter(v[3] for v in data)
    parts = defaultdict(list)
    for key, line, y, group in data:
        role = assign(group, counts[group], len(data), seed)
        parts[role].append((line, key, y, group))
    report = dict(
        schema=SCHEMA,
        source_sha256=digest,
        rdkit=rdBase.rdkitVersion,
        seed=seed,
        rows=sum(raw.values()),
        raw_labels=raw,
        retained=len(data),
        excluded=Counter(r for _, r in rejected),
        scaffolds=len(counts),
        parts={},
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        root = Path(tmp)
        with (root / "excluded.csv").open("w", newline="") as f:
            csv.writer(f).writerows([("record", "reason"), *rejected])
        for name in PARTS:
            rows = parts[name]
            ys = Counter(r[2] for r in rows)
            if min(ys[0], ys[1]) < 2:
                raise ValueError(f"insufficient classes for {name}")
            file = root / f"{name}.csv"
            with file.open("w", newline="") as f:
                csv.writer(f).writerows([("record", "smiles", "y", "scaffold"), *rows])
            report["parts"][name] = dict(
                n=len(rows),
                positive=ys[1],
                groups=len({r[3] for r in rows}),
                sha256=sha(file),
            )
        if sum(p["groups"] for p in report["parts"].values()) != len(counts):
            raise ValueError("scaffold overlap")
        dump(root / "audit.json", report)
        os.rename(root, out)
    return report


def load(root, name):
    meta = read(root / "audit.json")
    path = root / f"{name}.csv"
    if (
        meta["rdkit"] != rdBase.rdkitVersion
        or meta["schema"] != SCHEMA
        or sha(path) != meta["parts"][name]["sha256"]
    ):
        raise ValueError("split hash or chemistry version mismatch")
    with path.open() as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--csv", type=Path, default=Path("data/raw_data/HIV_data.csv"))
    cli.add_argument("--out", type=Path, default=Path("runs/split"))
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    print(json.dumps(prepare(args.csv, args.out, args.seed), indent=2))
