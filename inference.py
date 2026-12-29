"""Stream local predictions as JSON Lines, preserving invalid rows and order."""

import argparse
import json
import sys
from pathlib import Path

from web.engine.runtime import Engine, Invalid


def rows(engine, lines):
    for n, line in enumerate(lines, 1):
        try:
            result = engine.score(line.rstrip("\r\n"))
        except Invalid as exc:
            result = {"error": str(exc)}
        yield dict(line=n, release=engine.meta["id"], primary=engine.meta["primary"], **result)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--release", type=Path, default=Path("web/release"))
    args = cli.parse_args()
    engine = Engine(args.release)
    for row in rows(engine, sys.stdin):
        print(json.dumps(row, allow_nan=False))
