"""Run every training stage in a fresh process, without changing the served release."""

import argparse
import importlib.metadata
import os
import platform
import subprocess
import sys
from pathlib import Path

from pipeline.data import dump, sha


def positive(x):
    n = int(x)
    if n < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--csv", type=Path, default=Path("data/raw_data/HIV_data.csv"))
    cli.add_argument("--run", type=Path, required=True)
    cli.add_argument("--epochs", type=positive, default=25)
    cli.add_argument("--generation-epochs", type=positive, default=12)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if not 0 <= args.seed < 2**32:
        cli.error("seed must be a uint32")
    run = args.run
    run.mkdir(parents=True, exist_ok=False)
    split = run / "split"
    stages = [
        ("data", "--csv", args.csv, "--seed", args.seed, "--out", split),
        (
            "fit",
            "--data",
            split,
            "--out",
            run / "fit",
            "--epochs",
            args.epochs,
            "--seed",
            args.seed,
        ),
        (
            "generate",
            "--data",
            split,
            "--out",
            run / "generation",
            "--epochs",
            args.generation_epochs,
            "--seed",
            args.seed,
        ),
        (
            "release",
            "--data",
            split,
            "--fit",
            run / "fit",
            "--generation",
            run / "generation",
            "--out",
            run / "release",
        ),
    ]
    versions = {
        k: importlib.metadata.version(k)
        for k in ("torch", "scikit-learn", "rdkit", "selfies", "numpy", "scipy")
    }
    sources = {str(p): sha(p) for d in ("pipeline", "web/engine") for p in Path(d).glob("*.py")}
    dump(
        run / "run.json",
        dict(
            versions=versions,
            python=platform.python_version(),
            files=sources,
            argv=sys.argv,
        ),
    )
    for name, *argv in stages:
        print(f"Running {name}", flush=True)
        subprocess.run(
            [sys.executable, "-m", f"pipeline.{name}", *map(str, argv)],
            check=True,
            env={**os.environ, "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "3"},
        )


if __name__ == "__main__":
    main()
