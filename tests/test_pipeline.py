import json
import shutil
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from app import app
from inference import rows
from pipeline.data import PARTS, assign, curate, load, prepare, sha
from pipeline.fit import BondNet, graph_fit, pack
from pipeline.generate import LanguageModel, train
from pipeline.release import bootstrap, metrics
from web.api import lab
from web.engine.chem import EDGE_DIM, NODE_DIM, Invalid, graph, parse, scaffold
from web.engine.runtime import Engine, graph_logit, recurrent_step

ROOT = Path("web/release")
client = TestClient(app)
torch.set_num_threads(1)


@pytest.mark.parametrize(
    "s,reason",
    [
        ("", "empty"),
        ("   ", "empty"),
        ("Xx", "invalid_smiles"),
        ("C", "atom_count"),
        ("CCO.[Na+]", "multiple_fragments"),
        ("C" * 513, "too_long"),
        ("CCO test", "invalid_text"),
        ("C" * 101, "atom_count"),
        ("[Na]C", "element"),
        ("[13CH3]C", "atom_state"),
        ("C[CH2]", "atom_state"),
        ("C[*]", "atom_count"),
        ("CC[*]", "element"),
        ("C1CC", "invalid_smiles"),
        ("C\u0000O", "invalid_text"),
        ("CCO |a|", "invalid_text"),
    ],
)
def test_invalid(s, reason):
    with pytest.raises(Invalid, match=reason):
        parse(s)


def test_identity_and_edges():
    a, key = parse("OCC")
    assert key == parse("CCO")[1]
    assert parse("C[C@H](N)O")[1] != parse("C[C@@H](N)O")[1]
    assert scaffold(a) == scaffold(parse("CCCCC")[0])
    assert scaffold(parse("Oc1ccccc1")[0]) == scaffold(parse("Cc1ccccc1")[0])
    x, e, b = graph(a)
    assert x.shape == (3, NODE_DIM) and e.shape == (2, 4) and b.shape == (4, EDGE_DIM)
    assert np.array_equal(e[:, ::2], e[::-1, 1::2])
    assert np.array_equal(b[::2], b[1::2])


def test_duplicate_conflict_and_disjoint(tmp_path):
    source = tmp_path / "s.csv"
    source.write_text("smiles,HIV_active\nOCC,0\nCCO,1\nCCC,1\nCCC,1\nbad,0\n")
    data, excluded, raw = curate(source)
    assert len(data) == 1 and sum(raw.values()) == 5
    assert [r for _, r in excluded] == ["conflicting_labels"] * 2 + ["duplicate", "invalid_smiles"]
    with pytest.raises(ValueError, match="insufficient"):
        prepare(source, tmp_path / "split", 42)
    assert not (tmp_path / "split").exists()
    assert assign("x", 100, 1000, 42) == "train"


@pytest.mark.parametrize(
    "source",
    [
        "smiles,smiles,HIV_active\na,a,0",
        "smiles\nCC",
        "smiles,HIV_active\nCC,3",
        "smiles,HIV_active,activity\nCC,0,CA",
        "smiles,HIV_active\nCC",
    ],
)
def test_invalid_dataset(source, tmp_path):
    file = tmp_path / "csv"
    file.write_text(source)
    with pytest.raises(ValueError):
        curate(file)


def test_data_round_trip(tmp_path):
    source = tmp_path / "input.csv"
    source.write_text(
        "smiles,HIV_active\n"
        + "".join("C1" + "C" * i + "1," + str(i % 2) + "\n" for i in range(2, 99))
    )
    out = tmp_path / "split"
    for seed in range(50):
        try:
            report = prepare(source, out, seed)
            break
        except ValueError as e:
            assert "insufficient classes" in str(e)
    assert report["retained"] == 97
    sets = [{r["scaffold"] for r in load(out, k)} for k in PARTS]
    assert all(not x & y for x, y in combinations(sets, 2))
    with pytest.raises(FileExistsError):
        prepare(source, out, seed)
    (out / "test.csv").write_text("changed")
    with pytest.raises(ValueError, match="hash"):
        load(out, "test")


def test_saved_weights_match_training_implementation():
    eng = Engine(ROOT)
    model = BondNet()
    model.load_state_dict({k: torch.from_numpy(v) for k, v in eng.models["graph"].items()})
    model.eval()
    x = [graph(parse(s)[0]) for s in ("CCO", "F/C=C/F", "N[C@@H](C)C(=O)O", "c1ccccc1")]
    with torch.inference_mode():
        expected = model(*pack(x)).numpy()
        assert model(*pack(x[:1])).shape == (1,)
    logits = [graph_logit(eng.models["graph"], 3, g) for g in x]
    np.testing.assert_allclose(logits, expected, atol=2e-5)
    state = eng.models["generator"]
    generator = LanguageModel(len(eng.meta["generator"]["vocab"]))
    generator.load_state_dict({k: torch.from_numpy(v) for k, v in state.items()})
    tokens = np.array([[1, 4, 5, 2], [1, 7, 4, 9]])
    h = np.zeros((2, 64), np.float32)
    steps = []
    for token in tokens.T:
        h, output = recurrent_step(state, token, h)
        steps.append(output)
    np.testing.assert_allclose(
        np.stack(steps, 1), generator(torch.tensor(tokens)).detach().numpy(), atol=3e-5
    )


def test_singleton_train_and_generate(tmp_path):
    examples = ["CCO", "CCC", "c1ccccc1", "CCCCCC", "CCCCC"]
    graphs = [graph(parse(s)[0]) for s in examples]
    y = np.array([0, 1, 0, 1, 0])
    model, stats = graph_fit(graphs, y, graphs, y, 1, 42)
    assert stats["epoch"] == 1
    info = train(examples, 1, 1, tmp_path)
    assert info["corpus"]["accepted"] == 3 and np.isfinite(info["train_nll"][0])


def test_score_guardrails():
    eng = Engine(ROOT)
    assert eng.score("CC(=O)Oc1ccccc1C(=O)O")["training_match"]
    eng.meta["min_similarity"] = 1.0
    row = eng.score("CCO")
    assert row["abstained"] and row["scores"]["morgan"]["call"] is None
    output = list(rows(eng, ["CCO\n", "\n", "OCC"]))
    assert output[1]["error"] == "empty" and output[0]["scores"] == output[-1]["scores"]


def test_artifacts_and_snapshot(tmp_path):
    eng = Engine(ROOT)
    assert eng.report["audit"]["source_sha256"] == sha("data/raw_data/HIV_data.csv")
    atlas = json.loads(Path("web/public/atlas.json").read_text())
    assert eng.report == atlas["report"]
    assert atlas["diagnostics"]["release"] == eng.meta["id"]
    assert atlas["diagnostics"]["generated"]["n"] == eng.report["generation"]["unique"]
    for r in atlas["examples"].values():
        current = eng.score(r["smiles"])
        for name, score in current["scores"].items():
            assert score["score"] == pytest.approx(r["scores"][name]["score"], abs=1e-6)
    shutil.copytree(ROOT, tmp_path / "broken")
    (tmp_path / "broken/graph.npz").write_bytes(b"bad")
    with pytest.raises(ValueError, match="release mismatch"):
        Engine(tmp_path / "broken")


def test_metrics():
    y = np.array([0, 1, 1, 0, 0, 1, 0, 1])
    p = np.linspace(0.01, 0.99, 8)
    assert metrics(y, p, 0.5)["confusion"] == [[2, 2], [2, 2]]
    with pytest.raises(ValueError):
        metrics(y * 0, p, 0.6)
    assert bootstrap(y, dict(morgan=p, graph=p), np.repeat(np.arange(4), 2), 20)["difference"] == [
        0.0,
        0.0,
    ]


def post(body):
    return client.post("/api/lab", json=body)


def test_inference_and_health():
    assert client.get("/").status_code == 200
    assert client.get("/api/lab").json()["status"] == "ready"
    assert client.get("/release/graph.npz").status_code == 404
    a = post(dict(op="predict", smiles=["CCO"]))
    assert a.headers["cache-control"] == "no-store"
    row = a.json()["rows"][0]
    assert row["structure"]["formula"] == "C2H6O"
    assert row["structure"]["geometry"]["xyz"]
    assert (
        post(dict(op="predict", smiles=["C" * 50])).json()["rows"][0]["structure"]["geometry"]
        is None
    )
    batch = post(dict(op="predict", smiles=["OCC", "CC.CC", "", "[Na+]"])).json()["rows"]
    assert [r["index"] for r in batch] == [0, 1, 2, 3]
    assert batch[0]["scores"] == row["scores"] and "structure" not in batch[0]
    assert all("error" in r for r in batch[1:])


@pytest.mark.parametrize(
    "bad",
    [
        {},
        [],
        None,
        dict(op="predict", smiles=[]),
        dict(op="predict", smiles=["C"] * 33),
        dict(op="predict", smiles=[1]),
        dict(op="generate", seed=-1),
        dict(op="generate", seed=True),
        dict(op="generate", seed=2**32),
        dict(op="predict", smiles=["CCO"], weights="/tmp/any"),
    ],
)
def test_reject_requests(bad):
    resp = client.post(
        "/api/lab", content=json.dumps(bad), headers={"Content-Type": "application/json"}
    )
    assert resp.status_code == 422


def test_errors(monkeypatch):
    assert client.post("/api/lab", content="x").status_code == 415
    header = {"content-type": "application/json"}
    assert client.post("/api/lab", headers=header, content="{").status_code == 400
    assert client.post("/api/lab", headers=header, content=" " * 25000).status_code == 413
    monkeypatch.setattr(
        lab, "get_engine", lambda: (_ for _ in ()).throw(FileNotFoundError("hidden"))
    )
    assert client.get("/api/lab").status_code == 503
    r = post(dict(op="predict", smiles=["CCO"]))
    assert r.status_code == 503 and "hidden" not in r.text


def test_sampling():
    a = post(dict(op="generate", seed=42)).json()
    b = post(dict(op="generate", seed=42)).json()
    assert a == b and sum(a["counts"].values()) == a["attempts"] == 12
    keys = [r["smiles"] for r in a["rows"]]
    assert len(set(keys)) == len(keys) > 0
    assert all(parse(k)[1] == k for k in keys)
    assert all("scores" not in row for row in a["rows"])
