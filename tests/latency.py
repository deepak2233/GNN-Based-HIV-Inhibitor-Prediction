"""Descriptive, sequential, local timing through the ASGI client. No remote traffic."""

import json
import time

import numpy as np
from fastapi.testclient import TestClient

from app import app
from pipeline.site import EXAMPLES


def run():
    timing = {}
    with TestClient(app) as client:
        release = client.get("/api/lab").json()["id"]
        for name, body in [
            ("single_3d", dict(op="predict", smiles=[EXAMPLES["Caffeine"]])),
            ("batch_32", dict(op="predict", smiles=list(EXAMPLES.values()) * 8)),
            ("generator_12", dict(op="generate", seed=42)),
        ]:
            latencies = []
            for i in range(55):
                if name == "generator_12":
                    body["seed"] = i
                start = time.perf_counter()
                resp = client.post("/api/lab", json=body)
                duration = (time.perf_counter() - start) * 1000
                result = resp.json()
                if (
                    resp.status_code != 200
                    or not result["rows"]
                    or any("error" in r for r in result["rows"])
                ):
                    raise ValueError("benchmark call failed")
                if i >= 5:
                    latencies.append(duration)
            timing[name] = {
                "p50_ms": round(float(np.median(latencies)), 2),
                "p95_ms": round(float(np.quantile(latencies, 0.95)), 2),
            }
    return {
        "release": release,
        "environment": "local CPU, warm TestClient, sequential, no network",
        "warmup": 5,
        "requests": 50,
        "measurements": timing,
    }


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
