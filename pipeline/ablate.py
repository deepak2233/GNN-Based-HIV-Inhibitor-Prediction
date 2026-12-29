"""Validation-only study of the three original architectures on the new inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from model.GNN1 import GNN1
from model.GNN2 import GNN2
from model.GNN3 import GNN3
from web.engine.chem import EDGE_DIM, NODE_DIM

from .data import dump, load, sha
from .fit import features, pack


def groups(ids, size):
    # The original graph heads contain BatchNorm, so fold singleton tails back in.
    parts = [ids[i : i + size] for i in range(0, len(ids), size)]
    if len(parts) > 1 and len(parts[-1]) == 1:
        parts[-2:] = [np.concatenate(parts[-2:])]
    return parts


def run(net, graphs, ids):
    x, e, b, batch, _ = pack([graphs[i] for i in ids])
    return net(x, b, e, batch).reshape(-1)


def study(data, out, epochs):
    out.mkdir(parents=True, exist_ok=False)
    _, train, y = features(load(data, "train"))
    _, val, vy = features(load(data, "validation"))
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((1 - y).sum() / y.sum())))
    target = torch.tensor(y, dtype=torch.float32)
    report = dict(
        audit=sha(data / "audit.json"),
        width=32,
        epochs=epochs,
        seed=42,
        validation_ap={},
    )
    for cls in (GNN1, GNN2, GNN3):
        torch.manual_seed(42)
        rng = np.random.default_rng(42)
        model = cls(
            feature_size=NODE_DIM,
            embedding_size=32,
            **({"edge_feature_size": EDGE_DIM} if cls is GNN3 else {}),
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        history = report["validation_ap"][cls.__name__] = []
        for epoch in range(epochs):
            model.train()
            for ids in groups(rng.permutation(len(y)), 192):
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(run(model, train, ids), target[ids])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 3, error_if_nonfinite=True)
                optimizer.step()
            model.eval()
            with torch.inference_mode():
                scores = torch.cat(
                    [run(model, val, ids) for ids in groups(np.arange(len(vy)), 192)]
                )
            history.append(float(average_precision_score(vy, scores.numpy())))
            print(cls.__name__, epoch + 1, history[-1], flush=True)
        dump(out / "ablation.json", report)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("runs/split"))
    cli.add_argument("--out", type=Path, default=Path("runs/ablation"))
    cli.add_argument("--epochs", type=int, default=5)
    args = cli.parse_args()
    torch.set_num_threads(3)
    study(**vars(args))
