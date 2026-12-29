"""Ingest: a rebuild without the CV PDF equals a full one, and a failed
ColBERT step leaves the old index alone. The models are stand-ins."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from scripts import ingest
from src.rag import ingest_pipeline, store

CV_TEXT = "SUMMARY\nBuilds retrieval systems in Python and FastAPI for a living.\n" \
          "SKILLS\nLanguages: Python, SQL and TypeScript, plus the usual tooling around them.\n"
FILES = ["chunks.jsonl", "bm25.json", "sources.json", "vectors.npy"]


class FakeEmbedder:
    dim = 4

    def embed(self, texts):
        return [[b / 255 + 0.01 for b in hashlib.sha256(t.encode()).digest()[:4]] for t in texts]


@pytest.fixture
def tree(tmp_path, monkeypatch):
    private, curated, out = tmp_path / "private", tmp_path / "curated", tmp_path / "storage"
    for d in (private, curated, out):
        d.mkdir()
    (private / "Rudra_CV.pdf").write_bytes(b"%PDF stand-in")
    (curated / "b.md").write_text("# Second\nThis document sorts after the other one, as it should.\n")
    (curated / "a.md").write_text("# First\nThis document sorts before the other one, as it should.\n")
    monkeypatch.setattr(ingest, "PRIVATE_DATA_DIR", str(private))
    monkeypatch.setattr(ingest, "CHUNKS_PATH", str(out / "chunks.jsonl"))
    monkeypatch.setattr(ingest, "SOURCES_PATH", str(out / "sources.json"))
    monkeypatch.setattr(store, "STORAGE_DIR", str(out))
    for name, file in (("CHUNKS_PATH", "chunks.jsonl"), ("VECTORS_PATH", "vectors.npy"),
                       ("BM25_PATH", "bm25.json"), ("COLBERT_VECS_PATH", "colbert_vecs.npz")):
        monkeypatch.setattr(store, name, str(out / file))
    for mod in (ingest, ingest_pipeline):
        monkeypatch.setattr(mod, "get_embedder", lambda: FakeEmbedder())
    monkeypatch.setattr(ingest_pipeline, "read_pdf_pages", lambda p: [{"page_label": "1", "text": CV_TEXT}])
    monkeypatch.setattr(ingest_pipeline, "precompute_doc_vectors",
                        lambda texts: [np.full((2, 3), len(t), dtype="float32") for t in texts])
    return tmp_path


def _snapshot(out):
    vecs = np.load(out / "colbert_vecs.npz", allow_pickle=True)["vecs"]
    return {f: (out / f).read_bytes() for f in FILES}, [v.tolist() for v in vecs]


def _names(out):
    return [json.loads(line)["metadata"]["file_name"]
            for line in (out / "chunks.jsonl").read_text(encoding="utf-8").splitlines()]


def test_curated_only_matches_a_full_ingest(tree):
    out, cv = tree / "storage", tree / "private" / "Rudra_CV.pdf"
    doc = tree / "curated" / "a.md"
    assert ingest.main([]) == 0
    first = _snapshot(out)

    cv.rename(tree / "elsewhere.pdf")
    assert ingest.main(["--curated-only"]) == 0
    assert _snapshot(out) == first                       # nothing changed: same index

    doc.write_text("# First\nThis document has been edited since the CV was last at hand.\n")
    assert ingest.main(["--curated-only"]) == 0
    without_cv = _snapshot(out)
    assert without_cv != first
    names = _names(out)
    assert names == sorted(names, key=["Rudra_CV.pdf", "a.md", "b.md"].index)

    (tree / "elsewhere.pdf").rename(cv)
    assert ingest.main([]) == 0
    assert _snapshot(out) == without_cv                  # and the same as a full ingest


def test_full_ingest_refuses_to_drop_the_cv(tree):
    assert ingest.main([]) == 0
    before = _snapshot(tree / "storage")
    (tree / "private" / "Rudra_CV.pdf").unlink()
    assert ingest.main([]) == 1
    assert _snapshot(tree / "storage") == before


def test_curated_only_refuses_an_index_with_other_private_sources(tree):
    assert ingest.main([]) == 0
    src = tree / "storage" / "sources.json"
    src.write_text(json.dumps({**json.loads(src.read_text()), "Transcript.pdf": "x"}))
    with pytest.raises(SystemExit, match=r"Transcript\.pdf"):
        ingest.main(["--curated-only"])


def test_colbert_failure_fails_and_leaves_the_index_alone(tree, monkeypatch):
    assert ingest.main([]) == 0
    before = _snapshot(tree / "storage")
    (tree / "curated" / "a.md").write_text("# First\nAn edit that must not reach the index half-way.\n")
    monkeypatch.setattr(ingest_pipeline, "precompute_doc_vectors", lambda texts: None)
    with pytest.raises(RuntimeError, match="ColBERT"):
        ingest.main([])
    assert _snapshot(tree / "storage") == before
