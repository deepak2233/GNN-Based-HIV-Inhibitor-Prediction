"""Check a proposed release against independently reconstructed data partitions."""

import argparse
from itertools import combinations
from pathlib import Path

from web.engine.runtime import Engine, signature

from .data import PARTS, load, read, sha


def verify(data, release):
    engine = Engine(release)
    meta = engine.meta
    audit = read(data / "audit.json")
    if meta["audit"] != sha(data / "audit.json") or engine.report["audit"] != audit:
        raise ValueError("release did not use the supplied data")
    rows = {part: load(data, part) for part in PARTS}
    for field in ("record", "smiles", "scaffold"):
        keys = {k: {r[field] for r in v} for k, v in rows.items()}
        for x, y in combinations(PARTS, 2):
            if keys[x] & keys[y]:
                raise ValueError(f"{field} overlap between {x} and {y}")
    retained = sum(len(r) for r in rows.values())
    if retained != audit["retained"] or retained + sum(audit["excluded"].values()) != audit["rows"]:
        raise ValueError("row counts do not reconcile")
    if {signature(r["smiles"]) for r in rows["train"]} != engine.known:
        raise ValueError("training identity mismatch")
    primary = max(meta["models"], key=lambda name: meta["models"][name]["validation_ap"])
    if primary != meta["primary"] or primary != engine.report["primary"]:
        raise ValueError("selection mismatch")
    test = engine.report["test"]
    if test["n"] != len(rows["test"]) or test["positives"] != sum(
        int(r["y"]) for r in rows["test"]
    ):
        raise ValueError("test population changed")
    for name, cfg in meta["models"].items():
        if not (
            0 < cfg["threshold"] <= 1
            and cfg["slope"] > 0
            and cfg["threshold"] == test[name]["threshold"]
        ):
            raise ValueError("invalid calibration or threshold")
        if sum(map(sum, test[name]["confusion"])) != test["n"]:
            raise ValueError("test counts do not reconcile")
    print("Verified", meta["id"], retained, "structures across four disjoint splits")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("runs/split"))
    cli.add_argument("--release", type=Path, default=Path("web/release"))
    args = cli.parse_args()
    verify(args.data, args.release)
