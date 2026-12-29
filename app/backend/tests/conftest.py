import pytest


@pytest.fixture(autouse=True)
def _no_model_preload(monkeypatch):
    # API tests stub out retrieval; don't load ~600MB of models at startup.
    monkeypatch.setenv("PRELOAD_MODELS", "false")


@pytest.fixture(autouse=True)
def _no_provider_calls(monkeypatch):
    # A test that forgets to stub the LLM must fail, not spend visitors' quota.
    from src.rag import llm

    def refuse(*a, **k):
        raise AssertionError("a test tried to call the LLM provider")

    monkeypatch.setattr(llm._session, "post", refuse)
