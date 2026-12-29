# app/backend/scripts/ingest.py
"""
Rebuild storage/ from the source documents.

    python -m scripts.ingest                  # needs data/private/Rudra_CV.pdf
    python -m scripts.ingest --curated-only   # after editing data/curated

--curated-only is for a machine without the CV PDF, which is not in git. It
keeps the CV's chunks from the committed index and rebuilds everything else,
giving the same files a full ingest would as long as the CV, the corrections
to it (source_corrections.py) and the way a CV is chunked have not changed.

Either way the FAQ cache is tied to the old index and is ignored until
`python -m scripts.precompute_faq` has run again.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

from src.core.config import PRIVATE_DATA_DIR
from src.rag.embedder import get_embedder
from src.rag.ingest_pipeline import ingest_paths
from src.rag.source_corrections import APPLIES_TO as CV_NAME
from src.rag.store import CHUNKS_PATH, STORAGE_DIR, HybridStore, StoredChunk

SOURCES_PATH = os.path.join(STORAGE_DIR, "sources.json")


def _collect_paths(curated_only: bool = False) -> list[str]:
    """
    Collect ingestible files from two directories:

      data/private/  — original source documents (PDFs)
      data/curated/  — hand-written / verified markdown

    Curated markdown exists because several sources do not survive automated
    extraction. Transcripts in particular are PDF tables that pypdf flattens
    into unbound column blocks (all subject codes, then all grades, then all
    subject names), so indexing them raw invites the model to pair the wrong
    grade with the wrong subject. education.md carries the verified version
    instead, and the raw transcript PDFs are deliberately NOT ingested.

    The IEEE paper and the patent publication are excluded for the same
    reason, plus two more:

      1. Junk-to-signal ratio: at 220-word windows the paper alone produced
         58 of 120 chunks (48% of the whole index) for a portfolio bot a
         recruiter uses to ask "what has Rudra worked on" — and a third of
         those chunks were the references list (raw DOIs / journal citation
         strings), not anything answerable.
      2. PII exposure: the raw PDFs contain co-authors' personal emails and,
         in the patent publication, a co-applicant's home mailing address. None of that belongs in a
         public-facing chatbot's index, identity guardrail or not — the
         guardrail stops it from being ATTRIBUTED to Rudra, but the raw text
         is still sitting there retrievable.

    projects.md already carries a clean, accurate summary of both (award,
    IEEE Xplore link, patent number/title/filing date) written for exactly
    the questions a recruiter would actually ask. That's kept; the raw PDFs
    are not ingested.
    """
    exts = {".pdf", ".txt", ".md"}
    excluded_pdfs = {
        "Copy of Cognitive-Chair (Final Draft).pdf",  # see docstring: junk ratio + co-author PII
        "Patent PDF.pdf",                              # see docstring: co-applicant home address
    }
    paths: list[str] = []

    private = Path(PRIVATE_DATA_DIR).resolve()
    curated = (private.parent / "curated").resolve()

    bases = [(curated, "curated")] if curated_only else [(private, "private"), (curated, "curated")]
    for base, label in bases:
        if not base.exists():
            print(f"{label} dir not found: {base}")
            continue
        found = sorted(
            str(p) for p in base.rglob("*")
            if p.suffix.lower() in exts and p.name not in excluded_pdfs
        )
        skipped = sorted(
            p.name for p in base.rglob("*")
            if p.suffix.lower() in exts and p.name in excluded_pdfs
        )
        print(f"{label}: {base}  ({len(found)} file(s))")
        for p in found:
            print("   -", Path(p).name)
        for name in skipped:
            print(f"   - {name}  [SKIPPED: see _collect_paths docstring]")
        paths.extend(found)

    return paths


def _committed_cv() -> tuple[list[StoredChunk], str]:
    """The CV's chunks and file hash from the existing index."""
    with open(CHUNKS_PATH, encoding="utf-8") as f:
        chunks = [StoredChunk(**json.loads(line)) for line in f]
    with open(SOURCES_PATH, encoding="utf-8") as f:
        sources = json.load(f)
    # Anything else that is not a curated .md can't be rebuilt from here, and
    # dropping it silently would shrink the index.
    other = [s for s in sources if s != CV_NAME and not s.endswith(".md")]
    cv = [c for c in chunks if c.metadata["file_name"] == CV_NAME]
    if other or not cv or CV_NAME not in sources:
        raise SystemExit(f"--curated-only can't rebuild this index (CV chunks: {len(cv)}, "
                         f"other private sources: {other}). Run a full ingest.")
    return cv, sources[CV_NAME]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--curated-only", action="store_true",
                    help="keep the committed CV chunks; rebuild the rest from data/curated")
    args = ap.parse_args(argv)
    print("Running ingest:", __file__)
    print("CWD:", os.getcwd())

    paths = _collect_paths(args.curated_only)
    names = [Path(p).name for p in paths]
    if not paths:
        print("No ingestible files found.")
        return 1
    if not args.curated_only and CV_NAME not in names:
        print(f"{CV_NAME} is not in data/private, so this would drop the CV from the "
              "index. Add it, or use --curated-only to keep the committed CV chunks.")
        return 1

    kept, cv_sha = _committed_cv() if args.curated_only else ([], None)
    embedder = get_embedder()
    store = HybridStore(embed_dim=embedder.dim)

    ingest_paths(paths, store, kept=kept)  # also saves the store

    # Fingerprint every source so CI can tell when a doc changed but the
    # index wasn't rebuilt (tests/test_index.py).
    sources = {
        # LF-normalised: git may check curated docs out with CRLF on Windows.
        Path(p).name: hashlib.sha256(Path(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for p in paths
    }
    if cv_sha:
        sources[CV_NAME] = cv_sha
    with open(SOURCES_PATH, "w", encoding="utf-8", newline="\n") as f:
        json.dump(sources, f, indent=2, sort_keys=True)

    print("Ingest complete.")
    print("   Output written to: ./storage (relative to app/backend)")
    print("   Next: python -m scripts.precompute_faq (the FAQ cache is off until then)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
