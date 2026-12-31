# Rudra's projects at a glance

<!--
  Written from the actual repositories, not from memory or marketing copy.
  Where the LinkedIn profile, the CV and the code disagree, the code is the
  source of truth; where the code was not available, the text says which
  document it follows. This overview replaces the "see projects.md" stub that
  used to sit in linkedin-profile.md.
-->

Rudra has six main projects and a portfolio site.

- **PersonaQuery:** a retrieval-augmented assistant that answers questions
  about him, with citations. Live on his portfolio site.
- **LLMRouter:** a gateway that sends each prompt to a cheap or a strong
  language model. An MVP, not load-tested.
- **Cognitive-Chair (2022, during the B.Tech, before the Master's):** a
  wheelchair steered by brain and eye signals. Published research, Best Paper
  at AIST 2022.
- **JobPilot:** agents that prepare job applications. A prototype.
- **HealthEcho:** a full-stack symptom chat app.
- **Deep Reinforcement Learning study:** DDPG, TD3, SAC and PPO compared on
  continuous control.
- **Personal portfolio site:** https://rudrajoshi.dev, built with React,
  TypeScript and three.js.

## PersonaQuery — grounded RAG over personal documents

**What it is:** PersonaQuery is this chatbot: a retrieval-augmented generation
assistant that Rudra built and deployed. It answers questions about him from his CV and from curated notes on
his education, awards, LinkedIn profile and projects, with inline citations. It
powers the "Ask my AI" section of https://rudrajoshi.dev.

**Architecture:** a Python FastAPI backend (`app/backend`) runs on Google Cloud
Run, and the portfolio, a React site, calls it. The repository also holds a
separate Next.js frontend (`app/frontend-next`).

**Generation:** Qwen3.8-27B on the Groq free tier, at temperature 0.2. Earlier
versions ran a multi-provider failover chain, then Anthropic Claude, then
Hugging Face Llama-3.3-70B.

**Grounding:** only the passages an answer cites are returned as its sources. Unless
it says the documents don't state the answer, a generated answer with no
citation is replaced with cited text from the documents.

**Repository:** https://github.com/RudraJoshi25/personaquery-rag-agent

## PersonaQuery retrieval pipeline

- **Search by meaning:** `BAAI/bge-small-en-v1.5` dense embeddings through
  FastEmbed (ONNX Runtime), 384-dimensional, compared by cosine similarity
- **Search by keyword:** BM25 (Okapi, via `rank-bm25`)
- **Fusion:** Reciprocal Rank Fusion, k=60, which combines ranks, so BM25 and
  cosine scores need no calibration
- **Reranking:** ColBERT late interaction (`answerai-colbert-small-v1`) scores
  every passage and picks the top eight
- **Profile:** one passage for each side of him (summary, degree, experience,
  projects, awards, about, current work) goes with every question, and "who is
  Rudra" gets just those
- **Chunking:** by section, with a size per document type: up to 90 words for
  the CV, 140 for LinkedIn and 160 for project notes
- **Storage:** a NumPy matrix plus JSONL chunks, with no external vector
  database

The retrieval, fusion, chunking and context packing are custom code, not a RAG
framework.

## PersonaQuery engineering and evaluation

**Engineering practices:** prompt-injection guardrails, per-IP rate limiting, a
response cache, precomputed answers for common questions, retry with backoff and
a circuit breaker around the LLM call, structured JSON logging with trace IDs,
and latency logging.

<!-- No score is stated here so that it cannot go stale. -->
**Evaluation:** an 18-item golden set measures retrieval hit-rate and recall@k,
answer keyword match and citation compliance. A second set of 190 visitor-style
questions checks that every passage a full answer needs was found. On every
push, CI runs ruff, the full pytest suite and both retrieval gates; the build
fails if hit-rate@8 drops below 0.90.

**Two bugs that shaped it:** one research paper once filled 69 of the 84
passages, so questions about Rudra brought back the paper and its co-authors'
details. The fix was a chunk size for each document type. Later, "who is Rudra
Joshi" favoured passages that repeat the name over the ones that describe him,
so the passages that sum him up now go with every question.

<!--
  Resolved against the code: an August 2026 LinkedIn summary named LangChain,
  LlamaIndex and Llama-3.3-70B. requirements.in lists neither framework and the
  model is Qwen3.8-27B through Groq, so that claim is not indexed.
-->

## LLMRouter — LLM gateway that picks the model

**What it is:** Rudra's OpenAI-compatible gateway, which sends each prompt to a
cheap or a strong model depending on how hard it is.

**Architecture:** a Go gateway serves `POST /v1/chat/completions` and asks a
separate Python (FastAPI) service to judge each prompt. Redis holds an
exact-match cache, and Prometheus and Grafana cover metrics.

**Routing decision:** the Python service scores a prompt from 0 to 1 with regex
and length heuristics. From 0.5 up it goes to the strong tier (`gpt-oss-120b`),
otherwise to the cheap one (`gpt-oss-20b`). If the scorer is down or too slow,
the cheap tier is used.

**Failover:** the gateway walks a ranked list of models, with a circuit breaker
and a rate limiter per provider. It reads the first line of a stream before
committing to it, so it can still switch provider. If the strong tier is down,
the cheap one answers and the response is marked as degraded.

## LLMRouter status, tests and known limits

**Status:** LLMRouter is an MVP. It has not been load-tested or run against real
providers, so no cost saving or latency has been measured.

**Tests:** 53 test functions, 44 in Go and 9 in Python. They cover fallback,
the circuit breaker, load shedding, a dead cache, a dead router and clients that
disconnect mid-stream. CI also runs `go vet` and `staticcheck`.

**Known weakness:** the scorer matches keywords, so it can be fooled. It rates
"Is P equal to NP?" as easy, with a score of 0. The gateway also has no
authentication yet.

**Authorship:** Claude wrote the first version in November 2026 at Rudra's
direction. Under the project's working agreement the AI assistant writes the
code, and Rudra directs, runs, measures and reviews it.

**Repository:** https://github.com/RudraJoshi25/LLMRouter

## HealthEcho — symptom analysis chatbot

**What it is:** A web app by Rudra where people describe symptoms in plain text
and receive brief health advice generated by a hosted LLM. It gives general
information and is no substitute for a doctor.

**Architecture:** Next.js 15 frontend (React, TypeScript, Tailwind CSS) posting
to an Express.js backend, which calls Together AI's
`Mixtral-8x7B-Instruct-v0.1` and returns the advice, rendered with a
typewriter animation.

**Endpoints:**
- `GET /api/health/check` — health check
- `POST /api/analyze/symptoms` — accepts `{ symptoms }`, returns
  `{ status, advice }`

**Deployment:** live at https://healthecho.vercel.app/.

<!--
  Resolved against the code: an August 2026 LinkedIn summary described
  HealthEcho as an anomaly-detection pipeline with scikit-learn and FastAPI.
  The repository is the Express.js and Mixtral chatbot described above.
-->

## JobPilot / job-agent — multi-agent job application pipeline

**What it is:** Rudra's multi-agent system that automates the job application
pipeline, from sourcing listings to tailoring documents and filling in forms.

**Architecture, as set out in its ARCHITECTURE.md:**
- **Layer 1, agents:** source, normalizer, match, resume, cover letter, QA,
  apply
- **Layer 2, guardrails engine** (`core/guardrails.py`): designed to wrap every
  agent call. Input checks: schema validation, PII detection, token-budget
  warnings above 8000 tokens and a rate limiter. Output checks: a detector for
  fabricated companies, dates and skills, schema validation, a minimum word
  count and a cost tracker
- **Layer 3, skill hooks** (`core/skill_hooks.py`)
- **Layer 4, dynamic orchestration** (`agents/master_agent.py`): priority
  queue, routing, retry logic, skill integration
- **Layer 5, strategic agent** (`agents/strategic_agent.py`): weekly
  performance analysis and recommendations

## JobPilot models, stack and status

**Model routing:** JobPilot's writing agents (resume tailoring in LaTeX, cover
letters through a critic-actor loop, strategic role targeting) run on Claude
Opus. Its routing and utility agents (orchestration, JD scoring) run on Claude
Haiku.

**Stack:** Python, Anthropic SDK, Playwright for browser automation, Pydantic
for schemas, Tenacity for retries, python-docx, PyYAML.

**Status:** Rudra's portfolio site calls JobPilot a prototype with no measured
results yet, and says the agents fill in the form and a person presses submit.

## Deep Reinforcement Learning — algorithm benchmarking study

**What it is:** Rudra's comparative analysis of deep RL algorithms in continuous
action spaces — DDPG, TD3, SAC and PPO — structured as a set of research
questions.

**Structure:** six research-question directories (RQ-1 through RQ6) covering
basic algorithm performance, comparative analysis, advanced performance
metrics and extended results, plus per-algorithm analysis directories:
`DDPG_analysis`, `TD3_Analysis`, `SAC_Cont_Analysis`, `PPO_Cont_Analysis`.

**Focus:** reward convergence, training stability, and sample efficiency
across random seeds — the axes on which these algorithms actually differ in
practice, as opposed to headline final scores.

**Stack:** Python 3.7+, OpenAI Gym and MuJoCo environments. MIT licensed.

**Repository:**
https://github.com/RudraJoshi25/Deep-Reinforcement-Learning

## Cognitive-Chair — brain-sensing wheelchair

**What it is:** An AI-based brain-sensing wheelchair for paraplegic and
quadriplegic users, controlled through EEG and EOG signals (via a
brain-computer interface) instead of the joystick a conventional electric
wheelchair requires. It is aimed at users who cannot operate a joystick at all.

**How it works, at a high level:** electrodes pick up brainwave activity
(the paper works with the standard Gamma/Beta/Alpha/Theta/Delta EEG bands),
a processing pipeline extracts features and decodes intended movement from
that signal, and the decoded command drives the wheelchair's motor
controller. The system follows the general BCI pattern: sense, decode, act.

**Published research:** Rudra co-authored the paper, which won Best Paper at
AIST 2022 and is on IEEE Xplore. The research was done during the B.Tech at
GSFC University.

<!--
  Venue, organiser, author list and link live in awards-and-certifications.md.
  The raw paper and patent PDFs are deliberately not ingested (see
  scripts/ingest.py): the paper alone was 48% of the index, and both hold other
  people's contact details. For deeper questions about the paper
  (accuracy, hardware, dataset), add clean prose here instead.
-->

## Personal portfolio site

**What it is:** Rudra's portfolio at https://rudrajoshi.dev, where this
assistant lives. It is a single page with his projects, career path, skills,
interests, the "Ask my AI" section and a contact form. Version 3 went live in
December 2026.

**Stack:** React 19, TypeScript, Vite and three.js, prerendered to static HTML
and served by a Cloudflare Worker. PersonaQuery, LLMRouter and Cognitive Chair
each have an interactive scene.

**Contact form:** it posts to the same Worker, which checks the origin,
rate-limits and validates the message, then mails it with Cloudflare Email
Sending.

**Ask section:** four suggested questions show answers written ahead of time,
which a visitor can ask again live. Typed questions go to the PersonaQuery API.
Each citation number opens the passage behind it, and an answer without a source
is not shown.
