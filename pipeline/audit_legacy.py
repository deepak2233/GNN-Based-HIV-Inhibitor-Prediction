"""Recompute legacy split diagnostics directly from the tracked CSVs."""

import csv
import json
from pathlib import Path

from rdkit import Chem, rdBase

from pipeline.data import sha
from web.engine.chem import scaffold


def audit():
    data = Path("data/split_data")
    groups = []
    keys = []
    text = []
    results = {}
    for name in ("train", "test"):
        with (data / f"HIV_{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        names = [r["smiles"] for r in rows]
        text.append(set(names))
        ss = []
        ids = []
        with rdBase.BlockLogs():
            for s in names:
                mol = Chem.MolFromSmiles(s)
                if mol is not None:
                    ss.append(scaffold(mol))
                    ids.append(Chem.MolToSmiles(mol))
        groups.append(ss)
        keys.append(set(ids))
        results[name] = dict(
            n=len(rows),
            positive=sum(int(r["HIV_active"]) for r in rows),
            unparsed=len(rows) - len(ss),
            unique=len(set(ids)),
            scaffolds=len(set(ss)),
        )
    common = set(groups[0]) & set(groups[1])
    results.update(
        shared_strings=len(text[0] & text[1]),
        shared_canonical=len(keys[0] & keys[1]),
        shared_scaffolds=len(common),
        test_rows_with_seen_scaffold=sum(s in common for s in groups[1]),
        same_plot=sha("outputs/GNN1/confusion_matrix.png")
        == sha("outputs/GNN3/confusion_matrix.png"),
    )
    return results


if __name__ == "__main__":
    print(json.dumps(audit(), indent=2))
