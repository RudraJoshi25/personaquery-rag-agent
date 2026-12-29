# tests/test_api.py
"""Phase 5: API hardening — input validation, rate limiting, no leaks."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
from starlette.requests import Request
from starlette.testclient import TestClient

from src import main
from src.api import rate_limit, routes_chat
from src.main import app
from src.rag import faq_cache, rerank, retrieve_custom, store


@pytest.fixture
def client(monkeypatch):
    # Fast, deterministic /chat: no model load, no LLM call.
    monkeypatch.setattr(
        routes_chat, "run_rag",
        lambda q, **k: {"answer": "stub [[cite:1]]", "sources": [], "trace_id": "t"},
    )
    # Generous fresh limiter so validation tests don't trip rate limiting.
    rate_limit._limiter = rate_limit.InProcessRateLimiter(limit=1000, window_s=60)
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


def test_valid_request_ok(client):
    r = client.post("/chat", json={"question": "What is my email?"})
    assert r.status_code == 200
    assert "answer" in r.json()


def test_large_body_refused_before_it_is_read(client):
    sent = []

    def chunks():  # no Content-Length
        for _ in range(100):
            sent.append(1)
            yield b"x" * 4096

    assert client.post("/chat", content=chunks()).status_code == 413
    r = client.post("/chat", json={"question": "x" * 20_000}, headers={"Origin": "http://localhost:3000"})
    assert r.status_code == 413 and "access-control-allow-origin" in r.headers


def test_one_visitor_cannot_spend_everyones_model_quota(client, monkeypatch):
    monkeypatch.setattr(routes_chat, "answer_quota", rate_limit.InProcessRateLimiter(limit=2, window_s=60))
    allowed = []
    monkeypatch.setattr(routes_chat, "run_rag", lambda q, may_generate, **k: allowed.append(may_generate()) or {})
    for _ in range(3):
        client.post("/chat", json={"question": "hi"})
    assert allowed == [True, True, False]


def test_empty_question_rejected(client):
    r = client.post("/chat", json={"question": "   "})
    assert r.status_code == 422
    assert "empty" in r.text.lower()


def test_oversized_question_rejected(client):
    r = client.post("/chat", json={"question": "x" * 5000})
    assert r.status_code == 422
    assert "too long" in r.text.lower()


def test_missing_field_rejected(client):
    r = client.post("/chat", json={})
    assert r.status_code == 422


def test_wrong_type_rejected(client):
    r = client.post("/chat", json={"question": {"nested": "obj"}})
    assert r.status_code == 422


def test_rate_limiting_throttles(monkeypatch):
    monkeypatch.setattr(
        routes_chat, "run_rag",
        lambda q, **k: {"answer": "ok", "sources": [], "trace_id": "t"},
    )
    rate_limit._limiter = rate_limit.InProcessRateLimiter(limit=3, window_s=60)
    with TestClient(app, raise_server_exceptions=False) as c:
        codes = [c.post("/chat", json={"question": "hello"}).status_code for _ in range(4)]
    assert codes[:3] == [200, 200, 200]
    assert codes[3] == 429


def test_rate_limit_response_clean(monkeypatch):
    monkeypatch.setattr(
        routes_chat, "run_rag",
        lambda q, **k: {"answer": "ok", "sources": [], "trace_id": "t"},
    )
    rate_limit._limiter = rate_limit.InProcessRateLimiter(limit=1, window_s=60)
    with TestClient(app, raise_server_exceptions=False) as c:
        c.post("/chat", json={"question": "hi"})
        r = c.post("/chat", json={"question": "hi"})
    assert r.status_code == 429
    assert "Retry-After" in r.headers
    body = r.text
    assert "Traceback" not in body


def test_induced_error_is_clean_no_leak(monkeypatch):
    """An internal exception returns a generic 500 with nothing sensitive leaked."""
    SECRET = "sk-supersecret-APIKEY-12345"

    def boom(*a, **k):
        raise RuntimeError(f"db exploded with creds {SECRET}")

    monkeypatch.setattr(routes_chat, "run_rag", boom)
    rate_limit._limiter = rate_limit.InProcessRateLimiter(limit=1000, window_s=60)
    with TestClient(app, raise_server_exceptions=False) as c:
        r = c.post("/chat", json={"question": "trigger error"})
    assert r.status_code == 500
    body = r.text
    assert SECRET not in body          # no secret leak
    assert "Traceback" not in body     # no stack trace
    assert "db exploded" not in body   # no raw exception message
    j = r.json()
    assert j["error"] == "internal_error"
    assert "trace_id" in j             # correlation id for server-side log


def test_spoofed_forwarded_for_cannot_dodge_limit(monkeypatch):
    """A client-chosen first XFF hop must not become a fresh identity."""
    monkeypatch.setattr(rate_limit, "TRUST_PROXY", True)
    monkeypatch.setattr(rate_limit, "TRUSTED_PROXY_HOPS", 0)
    monkeypatch.setattr(
        routes_chat, "run_rag",
        lambda q, **k: {"answer": "ok", "sources": [], "trace_id": "t"},
    )
    rate_limit._limiter = rate_limit.InProcessRateLimiter(limit=1, window_s=60)
    with TestClient(app, raise_server_exceptions=False) as c:
        codes = [
            c.post("/chat", json={"question": "hi"},
                   headers={"X-Forwarded-For": f"10.0.0.{i}, 203.0.113.7"}).status_code
            for i in range(2)
        ]
    assert codes == [200, 429]


def test_rate_limiter_memory_bounded():
    lim = rate_limit.InProcessRateLimiter(limit=5, window_s=60, maxsize=100)
    for i in range(1000):
        lim.check(f"10.0.{i // 256}.{i % 256}")
    assert lim._hits.stats()["size"] == 100


def test_cors_rejects_foreign_vercel_app(client):
    r = client.options("/chat", headers={
        "Origin": "https://evil.vercel.app",
        "Access-Control-Request-Method": "POST",
    })
    assert "access-control-allow-origin" not in r.headers


def _req(xff=None, peer="10.9.9.9"):
    lines = [xff] if isinstance(xff, str) else xff or []
    headers = [(b"x-forwarded-for", x.encode()) for x in lines]
    return Request({"type": "http", "headers": headers, "client": (peer, 1234)})


@pytest.fixture
def behind_proxies(monkeypatch):
    monkeypatch.setattr(rate_limit, "TRUST_PROXY", True)
    monkeypatch.setattr(rate_limit, "TRUSTED_PROXY_HOPS", 2)


def test_xff_three_entries_returns_client(behind_proxies):
    assert rate_limit.client_id(_req("198.51.100.4, 172.68.1.1, 10.0.0.2")) == "198.51.100.4"


def test_xff_spoofed_left_entry_ignored(behind_proxies):
    assert rate_limit.client_id(_req("6.6.6.6, 198.51.100.4, 172.68.1.1, 10.0.0.2")) == "198.51.100.4"


def test_xff_too_short_falls_back_to_peer(behind_proxies):
    assert rate_limit.client_id(_req("198.51.100.4, 10.0.0.2")) == "10.9.9.9"
    assert rate_limit.client_id(_req(None)) == "10.9.9.9"


def test_xff_ignored_without_trust_proxy(monkeypatch):
    monkeypatch.setattr(rate_limit, "TRUST_PROXY", False)
    assert rate_limit.client_id(_req("198.51.100.4, 172.68.1.1, 10.0.0.2")) == "10.9.9.9"


def test_startup_preloads_models(monkeypatch):
    calls = []
    monkeypatch.setattr(main, "warm_up", lambda: calls.append(1))
    monkeypatch.setenv("PRELOAD_MODELS", "true")
    with TestClient(app):
        pass
    assert calls == [1]


# --- caller identity on Cloud Run ---------------------------------------------
BACKEND = Path(__file__).resolve().parents[1]


def _proxy_config(**env):
    """(TRUST_PROXY, TRUSTED_PROXY_HOPS) as a fresh process would read them."""
    base = {k: v for k, v in os.environ.items()
            if k not in ("K_SERVICE", "TRUST_PROXY", "TRUSTED_PROXY_HOPS")}
    code = ("import dotenv; dotenv.load_dotenv = lambda *a: None\n"
            "from src.core import config as c; print([c.TRUST_PROXY, c.TRUSTED_PROXY_HOPS])")
    out = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env={**base, **env},
                         capture_output=True, text=True, check=True).stdout
    return tuple(json.loads(out.lower()))


def test_proxy_defaults_are_safe_everywhere():
    assert _proxy_config() == (False, 0)                        # no proxy: the header is forged
    assert _proxy_config(K_SERVICE="personaquery") == (True, 0)
    assert _proxy_config(K_SERVICE="personaquery", TRUST_PROXY="false") == (False, 0)


@pytest.fixture
def on_cloud_run(monkeypatch):
    monkeypatch.setattr(rate_limit, "TRUST_PROXY", True)
    monkeypatch.setattr(rate_limit, "TRUSTED_PROXY_HOPS", 0)


@pytest.mark.parametrize("xff", [
    "198.51.100.4",                                 # as Google sends it
    "6.6.6.6,198.51.100.4",                         # client sent its own header
    "6.6.6.6, 7.7.7.7, 198.51.100.4",
    ["6.6.6.6", "198.51.100.4"],                    # ... or a second header line
])
def test_cloud_run_identity_is_the_address_google_appended(on_cloud_run, xff):
    assert rate_limit.client_id(_req(xff)) == "198.51.100.4"


def test_ipv6_visitor_is_one_identity_per_64(on_cloud_run):
    ids = {rate_limit.client_id(_req(f"2001:db8:1:2::{i}")) for i in range(1, 5)}
    assert len(ids) == 1
    assert rate_limit.client_id(_req("2001:db8:1:3::1")) not in ids


def test_no_visitor_address_is_logged(monkeypatch, on_cloud_run):
    logged = []
    monkeypatch.setattr(rate_limit, "log_event", lambda *a, **k: logged.append((a, k)))
    rate_limit._limiter = rate_limit.InProcessRateLimiter(limit=1, window_s=60)
    rate_limit.rate_limit_dep(_req("198.51.100.4"))
    with pytest.raises(rate_limit.HTTPException):
        rate_limit.rate_limit_dep(_req("198.51.100.4"))
    assert [a[1] for a, _ in logged] == ["rate_limited"]
    assert "198.51" not in repr(logged) and "10.9.9.9" not in repr(logged)


# --- what a browser on another origin can see ---------------------------------
ORIGIN = {"Origin": "http://localhost:3000"}


def test_500_carries_cors_headers(client, monkeypatch):
    monkeypatch.setattr(routes_chat, "run_rag", lambda *a, **k: 1 / 0)
    r = client.post("/chat", json={"question": "hi"}, headers=ORIGIN)
    assert r.status_code == 500
    assert r.headers["access-control-allow-origin"] == ORIGIN["Origin"]


def test_429_retry_after_is_readable_cross_origin(client):
    rate_limit._limiter = rate_limit.InProcessRateLimiter(limit=0, window_s=60)
    rate_limit._limiter._hits.set("testclient", rate_limit.deque([rate_limit.time.monotonic()]))
    r = client.post("/chat", json={"question": "hi"}, headers=ORIGIN)
    assert r.status_code == 429
    assert int(r.headers["retry-after"]) > 0
    assert "retry-after" in r.headers["access-control-expose-headers"].lower()
    assert r.headers["access-control-allow-origin"] == ORIGIN["Origin"]


def test_api_docs_are_closed(client):
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


# --- /health ------------------------------------------------------------------
@pytest.fixture
def nothing_loaded(monkeypatch):
    from src.rag import embedder

    def refuse(*a, **k):
        raise AssertionError("/health tried to load a model")

    monkeypatch.setattr(retrieve_custom, "_store", None)
    monkeypatch.setattr(rerank, "_colbert", None)
    monkeypatch.setattr(faq_cache, "_cache", None)
    monkeypatch.setattr(faq_cache, "_index_match", None)
    monkeypatch.setattr(embedder, "Embedder", refuse)
    monkeypatch.setattr(rerank, "_get_colbert", refuse)


def test_health_before_loading(client, nothing_loaded):
    n = len(Path(store.CHUNKS_PATH).read_text(encoding="utf-8").splitlines())
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok" and body["chunks"] == n
    assert body["colbert_ready"] is False
    assert (body["faq_entries"], body["faq_matches_index"]) == (0, None)


def test_health_reports_what_is_loaded(client, nothing_loaded, monkeypatch):
    st = store.HybridStore(embed_dim=2)
    st.chunks = [store.StoredChunk("a", {}), store.StoredChunk("b", {})]
    st.colbert_vectors = [[1], [2]]
    monkeypatch.setattr(retrieve_custom, "_store", st)
    monkeypatch.setattr(rerank, "_colbert", object())
    monkeypatch.setattr(faq_cache, "_cache", {"entries": [{}] * 3})
    monkeypatch.setattr(faq_cache, "_index_match", True)
    body = client.get("/health").json()
    assert (body["chunks"], body["colbert_ready"], body["faq_entries"], body["faq_matches_index"]) == (2, True, 3, True)
    st.colbert_vectors = None                       # model alone is not enough
    assert client.get("/health").json()["colbert_ready"] is False


def test_health_503_without_a_usable_index(client, nothing_loaded, monkeypatch, tmp_path):
    monkeypatch.setattr(store, "CHUNKS_PATH", str(tmp_path / "missing.jsonl"))
    r = client.get("/health")
    assert r.status_code == 503 and r.json()["status"] == "index_unavailable"
    assert str(tmp_path) not in r.text
