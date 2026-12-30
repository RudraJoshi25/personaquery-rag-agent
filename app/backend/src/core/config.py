# src/core/config.py
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env from backend root if present
BACKEND_ROOT = Path(__file__).resolve().parents[2]  # .../backend
ENV_PATH = BACKEND_ROOT / ".env"
if ENV_PATH.exists():
    load_dotenv(ENV_PATH)

# Data
PRIVATE_DATA_DIR = os.getenv("PRIVATE_DATA_DIR", "../../data/private")
RAG_STORAGE_DIR = os.getenv("RAG_STORAGE_DIR", "storage")
LOG_DIR = Path(os.getenv("RAG_LOG_DIR", "logs"))

TOP_K = int(os.getenv("TOP_K", "8"))

# ONNX model cache. FastEmbed's default is the system temp dir, which on
# Render's native runtime is NOT carried over from the build: every cold
# start re-downloaded both models. Inside the project it survives the build.
MODEL_CACHE_DIR = os.getenv("FASTEMBED_CACHE_PATH", str(BACKEND_ROOT / ".models"))

# Retrieval toggles
RAG_VECTOR_ENABLED = os.getenv("RAG_VECTOR_ENABLED", "true").lower() in {"1", "true", "yes"}

# Safety
INJECTION_GUARD_ENABLED = os.getenv("INJECTION_GUARD_ENABLED", "true").lower() in {"1", "true", "yes"}

# API hardening
MAX_QUESTION_CHARS = int(os.getenv("MAX_QUESTION_CHARS", "300"))
RATE_LIMIT_REQUESTS = int(os.getenv("RATE_LIMIT_REQUESTS", "10"))
RATE_LIMIT_WINDOW_S = float(os.getenv("RATE_LIMIT_WINDOW_S", "60"))
# Model answers one visitor may have in 24 hours. The free tier's quota is one
# pool for everybody, and 200,000 tokens a day is only some 50 or 60 answers.
# Saved answers don't count and stay available.
VISITOR_DAILY_ANSWERS = int(os.getenv("VISITOR_DAILY_ANSWERS", "15"))
# Largest request body read. 300 characters of question fit many times over.
MAX_BODY_BYTES = int(os.getenv("MAX_BODY_BYTES", "8192"))
# Who the caller is, for rate limiting. Google's front end appends the address
# it saw as the LAST X-Forwarded-For entry of a direct run.app request, so
# hops=0 is right there, and nothing a client sends can move it. (Observed by
# others, not in Google's container contract; a load balancer or Cloudflare in
# front adds entries and needs a higher number.) Cloud Run always sets
# K_SERVICE; without it the header is not trusted unless TRUST_PROXY says so.
TRUST_PROXY = os.getenv(
    "TRUST_PROXY", "true" if os.getenv("K_SERVICE") else "false",
).lower() in {"1", "true", "yes"}
# Entries our own proxies append AFTER the caller's. Too low only makes
# visitors share a limit; too high lets a client choose its identity.
TRUSTED_PROXY_HOPS = int(os.getenv("TRUSTED_PROXY_HOPS", "0"))
# /docs and /openapi.json: off unless asked for (local development).
API_DOCS_ENABLED = os.getenv("API_DOCS_ENABLED", "false").lower() in {"1", "true", "yes"}
