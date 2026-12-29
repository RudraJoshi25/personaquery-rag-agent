"""FAQ cache must refuse to serve answers built from a different index."""
from __future__ import annotations

import json

import pytest

from src.rag import faq_cache


def test_stale_index_hash_disables_cache(tmp_path, monkeypatch):
    chunks = tmp_path / "chunks.jsonl"
    chunks.write_text('{"text": "a"}\n', encoding="utf-8")
    faq = tmp_path / "faq_cache.json"
    entry = {"question": "q", "answer": "a", "embedding": [1.0]}
    monkeypatch.setattr(faq_cache, "CHUNKS_PATH", chunks)
    monkeypatch.setattr(faq_cache, "FAQ_PATH", faq)
    monkeypatch.setattr(faq_cache, "FAQ_ENABLED", True)

    for sha, expect_loaded in ((faq_cache.index_sha(chunks), True), ("other", False)):
        faq.write_text(json.dumps({"index_sha": sha, "entries": [entry]}), encoding="utf-8")
        monkeypatch.setattr(faq_cache, "_loaded", False)
        monkeypatch.setattr(faq_cache, "_cache", None)
        assert (faq_cache._load() is not None) is expect_loaded


class _Embedder:
    """[1, 0] for anything about email, [0, 1] otherwise; counts the calls."""

    def __init__(self):
        self.embedded = []

    def embed(self, texts):
        self.embedded += texts
        return [[1.0, 0.0] if "email" in t.lower() else [0.0, 1.0] for t in texts]

    def embed_query(self, text):
        return self.embed([text])[0]


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """cache(entries) -> the embedder in use, with those entries installed."""
    from src.rag import embedder
    from src.rag.cache import get_embedding_cache

    chunks, faq = tmp_path / "chunks.jsonl", tmp_path / "faq_cache.json"
    chunks.write_text('{"text": "a"}\n', encoding="utf-8")
    for name, value in {"CHUNKS_PATH": chunks, "FAQ_PATH": faq, "FAQ_ENABLED": True,
                        "_loaded": False, "_cache": None, "_index_match": None}.items():
        monkeypatch.setattr(faq_cache, name, value)
    get_embedding_cache().clear()
    fake = _Embedder()
    monkeypatch.setattr(embedder, "get_embedder", lambda: fake)

    def install(entries):
        faq.write_text(json.dumps({"index_sha": faq_cache.index_sha(chunks), "entries": entries}),
                       encoding="utf-8")
        return fake
    yield install
    get_embedding_cache().clear()


BIO, PITCH, MAIL = "Who is Rudra Joshi?", "Why should we hire Rudra?", "What is the email?"


@pytest.mark.parametrize("q, answer", [
    ("who is he", BIO), ("tell me about him", BIO), ("why should i hire him", PITCH), ("is he any good", PITCH),
    ("his email", MAIL),
    # needs the model: another length, a negation, half of two questions
    ("describe rudra in two sentences", None), ("why not hire him", None),
    ("doesn't he have an email", None), ("his email and his visa status", None),
    # not about Rudra in general, so never the bio
    ("how do i hire him", None), ("are you human", None), ("what did he do in 2022?", None),
])
def test_which_saved_answer(cache, monkeypatch, q, answer):
    fake = cache([{"question": q_, "answer": q_, "embedding": v}
                  for q_, v in ((BIO, [0.0, 1.0, 0.0]), (PITCH, [0.0, 1.0, 0.0]), (MAIL, [1.0, 0.0, 0.0]))])
    # 0.9 from the email entry when it is about email, otherwise close to nothing.
    monkeypatch.setattr(fake, "embed_query", lambda t: [0.9, 0.0, 0.436] if "email" in t else [0.0, 0.5, 0.866])
    hit = faq_cache.lookup_faq(q)
    assert (hit and hit["faq_matched"]) == answer


def test_entries_without_embedding_are_embedded_once(cache):
    fake = cache([{"question": "What is the email?", "answer": "e"},
                  {"question": "Where?", "answer": "w", "embedding": [0.0, 1.0]}])
    assert faq_cache.status() == {"faq_entries": 0, "faq_matches_index": None}
    for _ in range(2):
        assert faq_cache.lookup_faq("his email")["answer"] == "e"
    assert fake.embedded == ["What is the email?", "his email"]
    assert faq_cache.status() == {"faq_entries": 2, "faq_matches_index": True}


def test_embedding_failure_keeps_the_other_entries(cache, monkeypatch):
    fake = cache([{"question": "Hand-written", "answer": "h"},
                  {"question": "What is the email?", "answer": "e", "embedding": [1.0, 0.0]}])
    monkeypatch.setattr(fake, "embed", lambda texts: 1 / 0)
    assert [e["answer"] for e in faq_cache._load()["entries"]] == ["e"]


def test_miss_shares_its_embedding_and_logs_no_question_text(cache, monkeypatch):
    from src.rag.cache import cached_embed

    fake = cache([{"question": "What is the email?", "answer": "e", "embedding": [1.0, 0.0]}])
    logged = []
    monkeypatch.setattr(faq_cache, "log_event", lambda *a, **k: logged.append((a, k)))
    assert faq_cache.lookup_faq("my private words") is None
    assert cached_embed("my private words", fake.embed_query)[1] is True  # what retrieval does next
    assert fake.embedded == ["my private words"]
    (args, fields), = logged
    assert args[1] == "faq_miss" and fields["q_len"] == 16 and fields["best_score"] == 0.0
    assert "private" not in repr(logged)
