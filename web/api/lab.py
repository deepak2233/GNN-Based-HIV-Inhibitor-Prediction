"""Read-only inference surface. The deployment root contains api, engine and release."""

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
import json
import logging
import threading
import time
from functools import lru_cache
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool

if __package__ == "web.api":
    from web.engine.runtime import Engine, Invalid
    from web.engine.view import describe
else:
    from engine.runtime import Engine, Invalid
    from engine.view import describe

app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("molgraph")
slots = threading.BoundedSemaphore(4)
MAX_BODY = 24 * 1024


@lru_cache(maxsize=1)
def get_engine():
    return Engine(ROOT / "release")


def response(payload, status=200):
    return JSONResponse(
        payload,
        status_code=status,
        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"},
    )


def execute(payload):
    engine = get_engine()
    result = dict(id=engine.meta["id"], primary=engine.meta["primary"])
    if payload["op"] == "predict":
        output = []
        values = payload["smiles"]
        for i, value in enumerate(values):
            try:
                row = engine.score(value)
                if len(values) == 1:
                    row["structure"] = describe(row["smiles"], True)
                output.append(dict(index=i, **row))
            except Invalid as exc:
                output.append(dict(index=i, error=str(exc)))
        result["rows"] = output
    else:
        rows, counts = engine.sample(payload["seed"], 12)
        result.update(
            seed=payload["seed"],
            counts=counts,
            attempts=12,
            rows=[
                dict(smiles=s, training_match=seen, structure=describe(s))
                for s, seen in rows.items()
            ],
        )
    return result


def validate(body):
    if type(body) is not dict:
        return False
    if body.get("op") == "predict" and set(body) == {"op", "smiles"}:
        values = body["smiles"]
        return (
            type(values) is list and 1 <= len(values) <= 32 and all(type(s) is str for s in values)
        )
    return (
        set(body) == {"op", "seed"}
        and body["op"] == "generate"
        and type(body["seed"]) is int
        and 0 <= body["seed"] <= 2147483647
    )


@app.get("/api/lab")
def health():
    try:
        engine = get_engine()
        return response(dict(status="ready", id=engine.meta["id"], primary=engine.meta["primary"]))
    except Exception:
        log.error("model initialisation failed")
        return response({"status": "unavailable"}, 503)


@app.post("/api/lab")
async def predict(request: Request):
    if (
        request.headers.get("content-type", "").partition(";")[0].strip().lower()
        != "application/json"
    ):
        return response({"error": "expected_json"}, 415)
    raw = bytearray()
    async for chunk in request.stream():
        if len(raw) + len(chunk) > MAX_BODY:
            return response({"error": "request_too_large"}, 413)
        raw.extend(chunk)
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        return response({"error": "invalid_json"}, 400)
    if not validate(body):
        return response({"error": "invalid_request"}, 422)
    if not slots.acquire(blocking=False):
        return response({"error": "busy"}, 429)
    started = time.monotonic()
    try:
        result = await run_in_threadpool(execute, body)
        log.info(
            "op=%s release=%s rows=%s elapsed_ms=%.1f",
            body["op"],
            result["id"],
            len(result["rows"]),
            1000 * (time.monotonic() - started),
        )
        return response(result)
    except Exception as exc:
        log.error("inference failed type=%s", type(exc).__name__)
        return response({"error": "inference_unavailable"}, 503)
    finally:
        slots.release()
