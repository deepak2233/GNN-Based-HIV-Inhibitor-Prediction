"""Train competitors and freeze selection. This module never reads test rows."""

import argparse
import copy
from pathlib import Path

import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from torch import nn

from web.engine.chem import EDGE_DIM, NODE_DIM, fingerprint, graph, parse

from .data import dump, load, sha


class BondNet(nn.Module):
    """Small edge-aware message passing network with skip connections."""

    def __init__(self, width=48, depth=3):
        super().__init__()
        self.atom = nn.Linear(NODE_DIM, width)
        self.bond = nn.Linear(EDGE_DIM, width)
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
            for _ in range(depth)
        )
        self.head = nn.Sequential(
            nn.Linear(2 * width, width), nn.ReLU(), nn.Dropout(0.2), nn.Linear(width, 1)
        )

    def forward(self, x, edge, bonds, batch, sizes):
        src, dst = edge
        h = self.atom(x)
        b = self.bond(bonds)
        for block in self.layers:
            m = torch.relu(h[src] + b)
            aggregated = torch.zeros_like(h).index_add_(0, dst, m)
            h = nn.functional.layer_norm(h + block(h + aggregated), (h.size(1),))
        pooled = h.new_zeros(len(sizes), h.size(1)).index_add_(0, batch, h)
        pooled = torch.cat([pooled / sizes, pooled / torch.sqrt(sizes)], 1)
        return self.head(pooled).reshape(-1)


def pack(items):
    x, e, b = zip(*items, strict=True)
    sizes = np.array(list(map(len, x)))
    offsets = np.cumsum(sizes) - sizes
    arrays = (
        np.concatenate(x),
        np.concatenate([edge + i for i, edge in zip(offsets, e, strict=True)], axis=1),
        np.concatenate(b),
        np.repeat(np.arange(len(items)), sizes),
        sizes[:, None].astype(np.float32),
    )
    return tuple(torch.from_numpy(a) for a in arrays)


def batches(graphs, indices, batch):
    for start in range(0, len(indices), batch):
        ids = indices[start : start + batch]
        yield ids, pack([graphs[i] for i in ids])


@torch.inference_mode()
def predict(model, graphs):
    model.eval()
    return torch.cat(
        [model(*args) for _, args in batches(graphs, np.arange(len(graphs)), 256)]
    ).numpy()


def graph_fit(train, y, val, vy, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = BondNet()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float((1 - y).sum() / y.sum())))
    target = torch.tensor(y, dtype=torch.float32)
    best = -1
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        for ids, args in batches(train, rng.permutation(len(y)), 192):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(*args), target[ids])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0, error_if_nonfinite=True)
            optimizer.step()
        score = float(average_precision_score(vy, predict(model, val)))
        history.append(score)
        print(f"BondNet epoch {epoch} validation AP {score:.5f}", flush=True)
        if score > best:
            best, checkpoint, chosen = score, copy.deepcopy(model.state_dict()), epoch
        if epoch - chosen >= 5:
            break
    model.load_state_dict(checkpoint)
    return model, dict(
        epoch=chosen,
        ap_history=history,
        width=model.atom.out_features,
        depth=len(model.layers),
    )


def features(rows):
    graphs = []
    matrix = []
    for row in rows:
        mol, key = parse(row["smiles"])
        if key != row["smiles"]:
            raise ValueError("noncanonical record")
        matrix.append(fingerprint(mol))
        graphs.append(graph(mol))
    return csr_matrix(np.stack(matrix)), graphs, np.array([int(r["y"]) for r in rows])


def calibrate(val, vy, cal, cy):
    # A two-parameter monotone sigmoid corrects the class-weight induced offset.
    fit = LogisticRegression(C=1e3).fit(cal.reshape(-1, 1), cy)
    slope, offset = float(fit.coef_[0, 0]), float(fit.intercept_[0])
    if slope <= 0:
        raise ValueError("nonpositive calibration slope, investigate before releasing")
    scores = expit(slope * val.astype(float) + offset)
    p, r, t = precision_recall_curve(vy, scores)
    f = 2 * p[:-1] * r[:-1] / np.maximum(1e-12, p[:-1] + r[:-1])
    idx = int(f.argmax())
    return dict(
        slope=slope,
        offset=offset,
        threshold=float(t[idx]),
        validation_f1=float(f[idx]),
        validation_ap=float(average_precision_score(vy, val)),
    )


def fit(root, out, epochs, seed):
    if epochs < 1:
        raise ValueError("positive epochs required")
    out.mkdir(parents=True, exist_ok=False)
    tx, tg, ty = features(load(root, "train"))
    vx, vg, vy = features(load(root, "validation"))
    cx, cg, cy = features(load(root, "calibration"))
    runs = []
    for c in (0.03, 0.3, 3.0):
        clf = LogisticRegression(
            C=c,
            solver="liblinear",
            class_weight="balanced",
            random_state=seed,
            max_iter=500,
        )
        clf.fit(tx, ty)
        score = float(average_precision_score(vy, clf.decision_function(vx)))
        runs.append((score, c, clf))
        print("Morgan", c, "validation AP", score, flush=True)
    _, best_c, linear = max(runs, key=lambda x: x[0])
    morgan = calibrate(linear.decision_function(vx), vy, linear.decision_function(cx), cy)
    morgan.update(c=best_c, grid=[dict(c=c, ap=score) for score, c, _ in runs])
    np.savez_compressed(out / "morgan.npz", coef=linear.coef_[0], bias=linear.intercept_)
    net, stats = graph_fit(tg, ty, vg, vy, epochs, seed)
    gnn = calibrate(predict(net, vg), vy, predict(net, cg), cy)
    gnn.update(stats)
    np.savez_compressed(
        out / "graph.npz",
        **{k: v.detach().cpu().numpy() for k, v in net.state_dict().items()},
    )
    models = {"morgan": morgan, "graph": gnn}
    chosen = max(models, key=lambda k: models[k]["validation_ap"])
    dump(
        out / "selection.json",
        dict(
            models=models,
            primary=chosen,
            seed=seed,
            audit=sha(root / "audit.json"),
            weights={k: sha(out / f"{k}.npz") for k in models},
        ),
    )
    print("locked primary:", chosen)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("runs/split"))
    cli.add_argument("--out", type=Path, default=Path("runs/fit"))
    cli.add_argument("--epochs", type=int, default=25)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    torch.set_num_threads(3)
    fit(args.data, args.out, args.epochs, args.seed)
