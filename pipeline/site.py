"""Produce a deterministic, versioned static preview from the actual models."""

import json
from pathlib import Path

from web.engine.runtime import Engine
from web.engine.view import describe

EXAMPLES = {
    "Caffeine": "Cn1c(=O)c2c(ncn2C)n(C)c1=O",
    "Aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "Paracetamol": "CC(=O)Nc1ccc(O)cc1",
    "Ibuprofen": "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
}


def build(root):
    engine = Engine(root / "release")
    examples = {}
    for name, s in EXAMPLES.items():
        row = engine.score(s)
        examples[name] = dict(**row, structure=describe(row["smiles"], True))
    diagnostics = json.loads(Path("docs/generation.json").read_text())
    if diagnostics["release"] != engine.meta["id"]:
        raise ValueError("refresh the structural profile for the selected release")
    text = json.dumps(
        dict(examples=examples, report=engine.report, diagnostics=diagnostics),
        allow_nan=False,
        separators=(",", ":"),
    )
    (root / "public" / "atlas.json").write_text(text + "\n")


if __name__ == "__main__":
    build(Path("web"))
