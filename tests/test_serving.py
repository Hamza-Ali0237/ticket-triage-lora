import json
import re

import httpx
import pytest
from fastapi.testclient import TestClient

from ticket_triage import serve
from ticket_triage.prompts import ROOT, load_labels, target

LABELS = load_labels()
GOOD = target(LABELS["products"][0], LABELS["issues"][0])


class Fake:
    def __init__(self, output=GOOD, up=True):
        self.output, self.up = output, up

    def complete(self, narrative):
        if not self.up:
            raise httpx.ConnectError("down")
        return self.output

    def healthy(self):
        return self.up


def client(backend):
    serve.app.dependency_overrides[serve.get_backend] = lambda: backend
    return TestClient(serve.app)


def test_triage_returns_the_two_labels():
    r = client(Fake()).post("/triage", json={"narrative": "An invented complaint."})
    assert r.status_code == 200
    body = r.json()
    assert {k: body[k] for k in ("product", "issue")} == json.loads(GOOD)
    assert body["raw"] == GOOD and body["latency_ms"] >= 0


def test_invalid_model_output_is_an_error_not_a_guess():
    r = client(Fake("probably a card thing")).post("/triage", json={"narrative": "x"})
    assert r.status_code == 502
    assert r.json()["detail"]["raw"] == "probably a card thing"
    assert "product" not in r.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"narrative": ""},
        {"narrative": "   "},
        {"narrative": 5},
        {"narrative": "x", "extra": 1},
        {"narrative": "x" * 20001},
    ],
)
def test_bad_requests_are_rejected(body):
    assert client(Fake()).post("/triage", json=body).status_code == 422


def test_health_and_backend_failure():
    assert client(Fake()).get("/health").status_code == 200
    down = client(Fake(up=False))
    assert down.get("/health").status_code == 503
    assert down.post("/triage", json={"narrative": "x"}).status_code == 503


def test_llama_server_sends_the_saved_prompt(tmp_path, monkeypatch):
    (tmp_path / "p.json").write_text(json.dumps({"prefix": "<", "suffix": ">"}))
    sent = {}

    def post(url, json, timeout):
        sent.update(json, url=url)
        return httpx.Response(200, json={"content": GOOD}, request=httpx.Request("POST", url))

    monkeypatch.setattr(serve.httpx, "post", post)
    backend = serve.LlamaServer("http://llama:8080/", tmp_path / "p.json")
    assert backend.complete("  hi  ") == GOOD
    assert (sent["prompt"], sent["url"]) == ("<hi>", "http://llama:8080/completion")
    assert sent["cache_prompt"] is False


def test_model_server_keeps_no_prompt_cache():
    start = (ROOT / "serving" / "start.sh").read_text()
    assert "--cache-ram 0" in start and "--parallel 1" in start


def test_missing_model_files_are_a_clean_503(monkeypatch, tmp_path):
    monkeypatch.setenv("SERVED_PROMPT", str(tmp_path / "nothing.json"))
    serve.app.dependency_overrides.clear()
    c = TestClient(serve.app)
    assert c.get("/health").status_code == 503
    assert c.post("/triage", json={"narrative": "x"}).status_code == 503


def test_page_and_its_files_are_served():
    c = client(Fake())
    assert "Ticket triage" in c.get("/").text
    for name in ("app.js", "style.css", "favicon.svg"):
        assert c.get(f"/{name}").status_code == 200
    assert "default-src 'self'" in c.get("/").headers["content-security-policy"]
    # the generated docs pages would pull scripts from a CDN
    assert c.get("/docs").status_code == 404


def test_shipped_files_point_at_no_other_host():
    for path in serve.STATIC.rglob("*"):
        if path.is_file():
            # the SVG namespace is a name, not something a browser fetches
            text = path.read_text().replace("http://www.w3.org/2000/svg", "")
            assert not re.search(r"""https?:|["'(]//""", text), path.name


def test_results_route_returns_what_the_files_hold(tmp_path):
    serve.app.dependency_overrides[serve.results_dir] = lambda: tmp_path
    c = client(Fake())
    assert c.get("/api/results").json() == {"systems": {}, "comparisons": []}
    (tmp_path / "C").mkdir()
    (tmp_path / "C" / "metrics.json").write_text('{"system": "C"}')
    (tmp_path / "D_vs_C.json").write_text('{"a_system": "D"}')
    assert c.get("/api/results").json() == {
        "systems": {"C": {"system": "C"}},
        "comparisons": [{"a_system": "D"}],
    }
    serve.app.dependency_overrides.clear()
