"""Public examples, request boundaries and backpressure for the released API."""

import csv
import json
import threading
from contextlib import ExitStack
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app import app
from web.api import lab

API = "/api/lab"
FIXTURE = Path(__file__).parent / "fixtures" / "screening.csv"
REQUEST = {"op": "predict", "smiles": ["CCO", "OCC"]}


@pytest.fixture
def client():
    with TestClient(app) as http:
        yield http


def test_readme_batch_matches_release_and_preserves_order(client):
    with FIXTURE.open(encoding="utf-8", newline="") as f:
        values = [row["smiles"] for row in csv.DictReader(f)]
    reply = client.post(API, json={"op": "predict", "smiles": values})
    assert reply.status_code == 200
    result = reply.json()
    report = json.loads(Path("web/public/atlas.json").read_text())["report"]
    assert client.get(API).json() == {
        "status": "ready",
        "id": report["id"],
        "primary": report["primary"],
    }
    assert result["id"] == report["id"] and result["primary"] == report["primary"]
    rows = result["rows"]
    assert [r["index"] for r in rows] == list(range(5))
    assert rows[0]["smiles"] == values[0]
    assert rows[2] == {"index": 2, "error": "multiple_fragments"}
    assert rows[3] == {"index": 3, "error": "invalid_smiles"}
    assert rows[1]["smiles"] == rows[4]["smiles"] == "CCO"
    assert rows[1]["scores"] == rows[4]["scores"]
    assert all("structure" not in r for r in rows)


def test_full_batch_keeps_duplicates(client):
    response = client.post(API, json={"op": "predict", "smiles": ["CCO"] * 32})
    assert response.status_code == 200
    rows = response.json()["rows"]
    assert [row["index"] for row in rows] == list(range(32))
    assert all(row["scores"] == rows[0]["scores"] for row in rows)


def test_exact_request_byte_limit(client):
    headers = {"Content-Type": "application/json; charset=utf-8"}
    body = json.dumps(REQUEST).encode().ljust(24 * 1024, b" ")
    assert client.post(API, headers=headers, content=body).status_code == 200
    oversized = client.post(API, headers=headers, content=body + b" ")
    assert oversized.status_code == 413
    assert oversized.json() == {"error": "request_too_large"}


def test_backpressure_and_recovery(client):
    # Occupy the four production slots without relying on request timing.
    with ExitStack() as occupied:
        for _ in range(4):
            assert lab.slots.acquire(blocking=False)
            occupied.callback(lab.slots.release)
        busy = client.post(API, json=REQUEST)
        assert busy.status_code == 429 and busy.json() == {"error": "busy"}
        assert client.get(API).status_code == 200
    assert client.post(API, json=REQUEST).status_code == 200


def test_failed_inference_returns_its_slot(client, monkeypatch):
    def fail(_):
        raise RuntimeError("private failure detail")

    monkeypatch.setattr(lab, "slots", threading.BoundedSemaphore(1))
    with monkeypatch.context() as fault:
        fault.setattr(lab, "execute", fail)
        failed = client.post(API, json=REQUEST)
        assert failed.status_code == 503
        assert failed.json() == {"error": "inference_unavailable"}
    assert client.post(API, json=REQUEST).status_code == 200


@pytest.mark.parametrize("seed", [0, 2**31 - 1])
def test_seed_boundaries_reconcile_all_draws(client, seed):
    response = client.post(API, json={"op": "generate", "seed": seed})
    assert response.status_code == 200
    result = response.json()
    counts = result["counts"]
    assert result["seed"] == seed
    assert sum(counts.values()) == result["attempts"] == 12
    assert len(result["rows"]) == counts.get("new_to_train", 0) + counts.get("seen", 0)
    assert sum(row["training_match"] for row in result["rows"]) == counts.get("seen", 0)


def test_seed_above_upper_bound(client):
    r = client.post(API, json={"op": "generate", "seed": 2**31})
    assert r.status_code == 422 and r.json() == {"error": "invalid_request"}
