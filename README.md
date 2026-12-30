# PersonaQuery — Grounded RAG over Personal Documents

PersonaQuery is a retrieval-augmented generation (RAG) assistant that answers
questions about a single person (Rudra Joshi) strictly from that person's own
documents, with inline citations and prompt-injection guardrails.

It is a **portfolio-scale** system: a small personal corpus, a hybrid retriever
built on local files, and a hosted LLM. See [Scope & Limitations](#scope--limitations).

---

## Architecture

```
data/private/*.pdf + data/curated/*.md
        │ ingest (per-document chunk profiles)
        ▼
storage/  chunks.jsonl · vectors.npy · bm25.json · colbert_vecs.npz · faq_cache.json

query ─▶ guardrails ─▶ response cache ─▶ FAQ cache
      ─▶ dense + BM25 ─▶ RRF fusion ─▶ ColBERT rerank ─▶ best 8 + profile passages
      ─▶ context pack ─▶ Qwen3.8-27B ─▶ citation guard ─▶ answer + sources
                                          (extractive fallback if the LLM is down)
```

| Layer        | Choice |
|--------------|--------|
| Backend      | FastAPI + Uvicorn (`app/backend`) |
| Frontends    | Portfolio at https://rudrajoshi.dev (React) calls the backend; `app/frontend-next` is a separate Next.js frontend |
| Embeddings   | `BAAI/bge-small-en-v1.5` via FastEmbed (ONNX, no torch), 384-dim |
| Keyword      | BM25 (`rank-bm25`) |
| Fusion       | Reciprocal Rank Fusion (k=60) |
| Rerank       | ColBERT late interaction (`answerai-colbert-small-v1`), vectors precomputed at ingest |
| LLM          | `qwen/qwen3.8-27b` via Groq free tier (OpenAI-compatible), temperature 0.2 |
| Vector store | NumPy matrix + JSONL chunks; no external DB |
| Deployment   | FastAPI backend on Google Cloud Run (Docker, `app/backend/Dockerfile`) |

---

## Running locally

```bash
cd app/backend
pip install -r requirements.txt
echo "GROQ_API_KEY=gsk_..." > .env                # free key from console.groq.com

python -m scripts.ingest                          # rebuild storage/ from data/ (needs the CV PDF)
python -m scripts.ingest --curated-only           # same, keeping the committed CV chunks
python -m scripts.precompute_faq                  # rebuild FAQ answers (hand-written, no LLM call)
python -m uvicorn src.main:app --reload           # serves /chat and /health

python -m pytest tests -q                         # unit + integration tests
python -m src.eval.gate                           # retrieval-only gate (no token needed)
python -m src.eval.retrieval_report               # 190 visitor questions, evidence coverage
python -m src.eval.answer_eval                    # visitor questions on the real model
```

Key environment variables:

| Var | Default | Purpose |
|-----|---------|---------|
| `GROQ_API_KEY` | — | Groq API key (required for generation) |
| `GROQ_CHAT_MODEL` | `qwen/qwen3.8-27b` | answer model |
| `TOP_K` | 8 | retrieved chunks |
| `RERANK_ENABLED` | true | ColBERT rerank |
| `FAQ_CACHE_ENABLED` | true | serve precomputed answers |
| `INJECTION_GUARD_ENABLED` | true | prompt-injection guard |
| `ANSWER_DEADLINE_S` | 25 | longest a visitor waits, retries included, before the extractive fallback |
| `FRONTEND_ORIGIN` | (none) | the site allowed to call the API from a browser; without it only localhost:3000 may |
| `RATE_LIMIT_REQUESTS` / `RATE_LIMIT_WINDOW_S` | 10 / 60 | requests per visitor per window, in seconds |
| `VISITOR_DAILY_ANSWERS` | 15 | model answers one visitor may have in 24 hours; saved answers don't count |
| `TRUST_PROXY` | true on Cloud Run, else false | read the visitor's address from `X-Forwarded-For` |
| `TRUSTED_PROXY_HOPS` | 0 | entries your own proxies append after the visitor's. Cloud Run's run.app address: 0. Render: 2. Raise it when a load balancer or Cloudflare goes in front; too high lets visitors dodge the limit |
| `LOG_MAX_BYTES` | 1000000 | size at which `logs/*.jsonl` rotate (one old file is kept) |
| `API_DOCS_ENABLED` | false | serve `/docs` and `/openapi.json` |

`GET /health` reports what the instance is really serving: chunk count, index
hash, whether ColBERT is ready, and whether the FAQ cache matches the index.
It answers 503 only when the index can't be read.

---

## Evaluation

Two sets, both run on every push; CI fails if either drops below 90%.

| Set | What it checks | Before (Nov 2026) | Now |
|-----|----------------|------------------:|----:|
| `qa.jsonl`, 18 questions | one expected snippet in the top 8 | 17/18 | 18/18 |
| `visitor_qa.jsonl`, 110 questions | every passage a full answer needs | 84%* | 100% |
| `visitor_qa.jsonl`, `unseen_1` (40) | the same, written by an AI agent that saw neither code nor documents | 82% | 97% |
| `visitor_qa.jsonl`, `unseen_2` (40) | a second such set, scored after the last change was chosen | 80% | 97% |

\* Without two questions on a project the documents did not mention then.

`unseen_2` is the fairest number: the others were used to choose fixes, and the
documents were improved along the way. About half of it repeats `unseen_1` in
other words; the 14 scored questions that don't reach 96%. "Now" also counts the profile
passages sent with every question, up to 15 passages against 8 before; the old
ranking given 13 reaches 83% on `unseen_2`.

These scores say the right passages reach the model, not that the answer is
good. `python -m src.eval.answer_eval` scores real answers and needs the Groq
key.

The research paper and patent PDFs are deliberately not ingested (co-author
PII, reference-list noise). `projects.md` summarises the paper and
`awards-and-certifications.md` the patent application.

---

## Scope & Limitations

- **Tiny, personal corpus** (58 passages). Retrieval metrics would not transfer
  unchanged to a large heterogeneous corpus.
- **Brute-force vector search** over an in-RAM matrix. Fine at this size.
- **Single LLM provider.** The FAQ cache and extractive fallback keep the bot
  answering during a provider outage; there is no second provider.
- **In-process rate limiter and caches**: single-instance only.
- **Retrieval is scored against labelled passages, answers by keywords and
  citations**, not by a semantic judge.
- **No authentication.** Single-persona, public read-only.
