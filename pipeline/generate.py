"""Fit a label-blind structural language model on training structures only."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import selfies as sf
import torch
from rdkit import Chem
from torch import nn

from web.engine.chem import parse

from .data import dump, load, sha

LIMIT = 80


class LanguageModel(nn.Module):
    def __init__(self, size, hidden=64):
        super().__init__()
        self.embedding = nn.Embedding(size, 32, padding_idx=0)
        self.gru = nn.GRU(32, hidden, batch_first=True)
        self.head = nn.Linear(hidden, size)

    def forward(self, x):
        h, _ = self.gru(self.embedding(x))
        return self.head(h)


def encode(s):
    mol, key = parse(s)
    if not 5 <= mol.GetNumHeavyAtoms() <= 50 or any(a.GetFormalCharge() for a in mol.GetAtoms()):
        return "outside_domain", None
    try:
        value = sf.encoder(s)
        tokens = list(sf.split_selfies(value))
        if len(tokens) > LIMIT:
            return "length", None
        if Chem.CanonSmiles(sf.decoder(value)) != key:
            return "roundtrip", None
        return "accepted", tokens
    except (sf.EncoderError, sf.DecoderError, ValueError, RuntimeError):
        return "encoding", None


def train(strings, epochs, seed, out):
    if epochs < 1:
        raise ValueError("positive epochs required")
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    counts = Counter()
    corpus = []
    for s in strings:
        reason, tokens = encode(s)
        counts[reason] += 1
        if tokens:
            corpus.append(tokens)
    if not corpus:
        raise ValueError("no eligible structures")
    vocab = ["<pad>", "<start>", "<end>"] + sorted(set(t for row in corpus for t in row))
    lookup = {v: i for i, v in enumerate(vocab)}
    sequences = [torch.tensor([1] + [lookup[t] for t in row] + [2]) for row in corpus]
    model = LanguageModel(len(vocab))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.004)
    loss_fn = nn.CrossEntropyLoss(ignore_index=0)
    history = []
    # Bucket similar lengths to reduce padding, shuffle batches every epoch.
    order = np.argsort([len(row) for row in sequences])
    batches = [order[i : i + 192] for i in range(0, len(order), 192)]
    for epoch in range(epochs):
        total = tokens_seen = 0
        for j in rng.permutation(len(batches)):
            x = nn.utils.rnn.pad_sequence([sequences[i] for i in batches[j]], batch_first=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x[:, :-1])
            loss = loss_fn(logits.flatten(0, 1), x[:, 1:].flatten())
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            n = int(x[:, 1:].count_nonzero())
            total += n * loss.item()
            tokens_seen += n
        history.append(total / tokens_seen)
        print(f"GRU epoch {epoch + 1}, train NLL {history[-1]:.4f}", flush=True)
    np.savez_compressed(
        out / "generator.npz",
        **{k: v.detach().numpy() for k, v in model.state_dict().items()},
    )
    return dict(
        vocab=vocab,
        limit=LIMIT,
        seed=seed,
        corpus=counts,
        train_nll=history,
        weights=sha(out / "generator.npz"),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--data", type=Path, default=Path("runs/split"))
    cli.add_argument("--out", type=Path, default=Path("runs/generation"))
    cli.add_argument("--epochs", type=int, default=12)
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    torch.set_num_threads(2)
    args.out.mkdir(parents=True, exist_ok=False)
    info = train(
        (r["smiles"] for r in load(args.data, "train")),
        args.epochs,
        args.seed,
        args.out,
    )
    info["audit"] = sha(args.data / "audit.json")
    dump(args.out / "generator.json", info)
