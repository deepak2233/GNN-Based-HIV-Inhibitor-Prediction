"""Stateless CPU inference. Only typed numeric arrays from a fixed release."""

import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import selfies as sf
from rdkit import rdBase

from .chem import SCHEMA, Invalid, fingerprint, graph, parse

FILES = {
    "graph.npz",
    "morgan.npz",
    "generator.npz",
    "reference.npz",
    "metadata.json",
    "report.json",
}


def signature(key):
    return hashlib.sha256(key.encode()).digest()[:16]


def read_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    if any(not np.isfinite(a).all() for a in arrays.values() if a.dtype.kind == "f"):
        raise ValueError("nonfinite model")
    return arrays


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -60, 60)))


def linear(x, state, key):
    return x @ state[key + ".weight"].T + state[key + ".bias"]


def graph_logit(state, depth, features):
    x, (src, dst), bonds = features
    h = linear(x, state, "atom")
    b = linear(bonds, state, "bond")
    for i in range(depth):
        m = np.maximum(h[src] + b, 0)
        total = np.zeros_like(h)
        np.add.at(total, dst, m)
        mid = np.maximum(linear(h + total, state, f"layers.{i}.0"), 0)
        h = h + linear(mid, state, f"layers.{i}.2")
        h = (h - h.mean(1, keepdims=True)) / np.sqrt(h.var(1, keepdims=True) + 1e-5)
    summary = np.concatenate([h.mean(0), h.sum(0) / np.float32(np.sqrt(len(h)))])
    return float(linear(np.maximum(linear(summary, state, "head.0"), 0), state, "head.3")[0])


def recurrent_step(state, tokens, hidden):
    x = state["embedding.weight"][tokens]
    gates = x @ state["gru.weight_ih_l0"].T + state["gru.bias_ih_l0"]
    feedback = hidden @ state["gru.weight_hh_l0"].T + state["gru.bias_hh_l0"]
    r, z, n = np.split(gates, 3, axis=-1)
    hr, hz, hn = np.split(feedback, 3, axis=-1)
    update = sigmoid(z + hz)
    hidden = update * hidden + (1 - update) * np.tanh(n + sigmoid(r + hr) * hn)
    return hidden, linear(hidden, state, "head")


def draw(state, config, seed, n):
    rng = np.random.default_rng(seed)
    vocab = config["vocab"]
    h = np.zeros((n, state["head.weight"].shape[1]), dtype=np.float32)
    tokens = np.ones(n, dtype=int)
    finished = np.zeros(n, dtype=bool)
    output = [""] * n
    for _ in range(config["limit"] + 1):
        h, logits = recurrent_step(state, tokens, h)
        logits[:, :2] = -np.inf
        # Gumbel-max samples one token from the untempered categorical distribution.
        tokens = (logits + rng.gumbel(size=logits.shape)).argmax(1)
        finished |= tokens == 2
        for i in np.flatnonzero(~finished):
            output[i] += vocab[tokens[i]]
        if finished.all():
            break
    return [s if done else None for s, done in zip(output, finished, strict=True)]


def generate(state, config, known, seed, n):
    counts = Counter()
    unique = {}
    for text in draw(state, config, seed, n):
        if text is None:
            counts["truncated"] += 1
            continue
        try:
            mol, key = parse(sf.decoder(text))
        except (Invalid, sf.DecoderError, ValueError, RuntimeError, IndexError):
            counts["invalid"] += 1
            continue
        if not 5 <= mol.GetNumHeavyAtoms() <= 50 or any(
            a.GetFormalCharge() for a in mol.GetAtoms()
        ):
            counts["outside_domain"] += 1
        elif key in unique:
            counts["duplicate"] += 1
        else:
            unique[key] = signature(key) in known
            counts["seen" if unique[key] else "new_to_train"] += 1
    return unique, dict(counts)


def support(ref, fp):
    query = np.packbits(fp)
    hits = np.bitwise_count(ref["packed"] & query).sum(axis=1)
    return float(np.max(hits / (ref["sizes"] + fp.sum() - hits)))


class Engine:
    def __init__(self, root):
        root = Path(root)
        self.manifest = json.loads((root / "manifest.json").read_text())
        if set(self.manifest) != FILES:
            raise ValueError("invalid release file set")
        for name, digest in self.manifest.items():
            if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
                raise ValueError(f"release mismatch for {name}")
        self.meta = json.loads((root / "metadata.json").read_text())
        self.report = json.loads((root / "report.json").read_text())
        if (
            self.meta["schema"] != SCHEMA
            or self.meta["rdkit"] != rdBase.rdkitVersion
            or self.report["id"] != self.meta["id"]
        ):
            raise ValueError("incompatible release")
        self.models = {k: read_arrays(root / f"{k}.npz") for k in ["morgan", "graph", "generator"]}
        self.reference = read_arrays(root / "reference.npz")
        self.known = {row.tobytes() for row in self.reference["keys"]}
        self.score("CCO")
        self.sample(0, 2)

    def score(self, s):
        mol, key = parse(s)
        fp = fingerprint(mol)
        m = self.models["morgan"]
        raw = {
            "morgan": float(fp @ m["coef"] + m["bias"][0]),
            "graph": graph_logit(
                self.models["graph"], self.meta["models"]["graph"]["depth"], graph(mol)
            ),
        }
        sim = support(self.reference, fp)
        seen = signature(key) in self.known
        weak = not seen and sim < self.meta["min_similarity"]
        scores = {}
        for name, logit in raw.items():
            cfg = self.meta["models"][name]
            p = float(sigmoid(cfg["slope"] * logit + cfg["offset"]))
            if not np.isfinite(p):
                raise ArithmeticError("invalid prediction")
            # Always expose the trained model's threshold estimate. Preserve
            # the coverage-gated call for consumers requiring supported decisions.
            model_call = bool(p >= cfg["threshold"])
            scores[name] = dict(
                score=p,
                threshold=cfg["threshold"],
                model_call=model_call,
                call=None if weak else model_call,
            )
        return dict(
            smiles=key,
            scores=scores,
            training_match=seen,
            similarity=sim,
            similarity_threshold=self.meta["min_similarity"],
            abstained=weak,
        )

    def sample(self, seed, n):
        return generate(self.models["generator"], self.meta["generator"], self.known, seed, n)
