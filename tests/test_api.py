"""API behaviour: input checks, missing key, separate memory per session."""
import pytest
from fastapi.testclient import TestClient

import server
from rag_engine import RetrievedChunk


class FakeStore:
    def __init__(self, chunks=3, **_):
        self.chunks = chunks

    def count(self):
        return self.chunks


class FakeEngine:
    def __init__(self, vector_store):
        self.history = []

    def chat(self, query, top_k=5):
        self.history.append(query)
        page = dict(doc_url="https://example.edu/a", doc_title="A", chunk_index=0)
        return "answer", [RetrievedChunk("low", score=0.2, **page), RetrievedChunk("high", score=0.9, **page)]

    def reset_memory(self):
        self.history = []


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "test")
    monkeypatch.setattr(server, "VectorStore", FakeStore)
    monkeypatch.setattr(server, "RAGEngine", FakeEngine)
    server._sessions.clear()
    with TestClient(server.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "healthy" and body["chunks_indexed"] == 3


def test_chat_returns_each_source_page_once_with_its_best_score(client):
    body = client.post("/chat", json={"query": "hi"}).json()
    assert body["answer"] == "answer"
    assert [s["score"] for s in body["sources"]] == [0.9]


@pytest.mark.parametrize("query", ["", "   ", "x" * 2001])
def test_bad_questions_are_rejected(client, query):
    assert client.post("/chat", json={"query": query}).status_code == 400


def test_missing_api_key_gives_a_clear_error(client, monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY")
    assert client.post("/chat", json={"query": "hi"}).status_code == 503


def test_empty_index_gives_a_clear_error(client):
    server.vector_store.chunks = 0
    assert client.post("/chat", json={"query": "hi"}).status_code == 503


def test_sessions_do_not_share_memory(client):
    client.post("/chat", json={"query": "one", "session_id": "a"})
    client.post("/chat", json={"query": "two", "session_id": "b"})
    assert server._sessions["a"].history == ["one"]
    assert server._sessions["b"].history == ["two"]
    client.post("/clear-memory?session_id=a")
    assert server._sessions["a"].history == [] and server._sessions["b"].history == ["two"]
