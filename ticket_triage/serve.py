"""API and web page in front of a llama.cpp server.

LLAMA_URL=http://127.0.0.1:8080 SERVED_PROMPT=model/served_prompt.json \
    uvicorn ticket_triage.serve:app

The narrative is never logged or stored.
"""

import json
import os
import time
from pathlib import Path

import httpx
from fastapi import Depends, FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field

from ticket_triage.prompts import ROOT, clip, load_labels, parse

MAX_NEW_TOKENS = 96
STATIC = Path(__file__).resolve().parent / "static"
SYSTEMS = ("majority", "A", "B", "C", "D", "E")
# the built-in docs pages load scripts from a CDN, so they are off
app = FastAPI(title="ticket triage", docs_url=None, redoc_url=None)


@app.middleware("http")
async def same_origin_only(request, call_next):
    response = await call_next(request)
    response.headers["Content-Security-Policy"] = "default-src 'self'; frame-ancestors 'none'"
    response.headers["X-Content-Type-Options"] = "nosniff"
    return response


class TriageRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)
    narrative: str = Field(min_length=1, max_length=20000)


class Triage(BaseModel):
    product: str
    issue: str
    raw: str
    latency_ms: int


class LlamaServer:
    def __init__(self, url, prompt_file):
        self.url = url.rstrip("/")
        self.prompt = json.loads(Path(prompt_file).read_text())

    def complete(self, narrative):
        r = httpx.post(
            f"{self.url}/completion",
            json={
                "prompt": self.prompt["prefix"] + clip(narrative) + self.prompt["suffix"],
                "n_predict": MAX_NEW_TOKENS,
                "temperature": 0,
                "top_k": 1,
                "repeat_penalty": 1.0,
                # evaluate as system E did: nothing reused between requests
                "cache_prompt": False,
            },
            timeout=120,
        )
        r.raise_for_status()
        return r.json()["content"]

    def healthy(self):
        try:
            return httpx.get(f"{self.url}/health", timeout=5).status_code == 200
        except httpx.HTTPError:
            return False


def get_backend():
    try:
        return LlamaServer(
            os.environ.get("LLAMA_URL", "http://127.0.0.1:8080"),
            os.environ.get("SERVED_PROMPT", "model/served_prompt.json"),
        )
    except (OSError, ValueError):
        raise HTTPException(503, "model files are not available") from None


def results_dir():
    return Path(os.environ.get("RESULTS_DIR", ROOT / "results"))


def read_json(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


@app.get("/health")
def health(backend=Depends(get_backend)):
    if not backend.healthy():
        raise HTTPException(503, "model server is not ready")
    return {"status": "ok"}


@app.post("/triage", response_model=Triage)
def triage(request: TriageRequest, backend=Depends(get_backend)):
    start = time.perf_counter()
    try:
        output = backend.complete(request.narrative)
    except (httpx.HTTPError, KeyError, ValueError):
        raise HTTPException(503, "model server failed") from None
    latency = round((time.perf_counter() - start) * 1000)
    result = parse(output, load_labels())
    if result is None:
        raise HTTPException(502, {"error": "invalid model output", "raw": output, "latency_ms": latency})
    return {**result, "raw": output, "latency_ms": latency}


@app.get("/api/results")
def results(folder: Path = Depends(results_dir)):
    """Whatever the saved files hold. Every number the page shows comes from here."""
    systems = {s: m for s in SYSTEMS if (m := read_json(folder / s / "metrics.json"))}
    comparisons = [c for p in sorted(folder.glob("*_vs_*.json")) if (c := read_json(p))]
    return {"systems": systems, "comparisons": comparisons}


# last, so that the routes above win
app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
