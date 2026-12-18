"""Chunking, hybrid search and chat, with a small fake embedding model (no downloads, no API key)."""
from types import SimpleNamespace

import numpy as np
import pytest

import rag_engine
from rag_engine import Chunk, Document, RAGEngine, TextChunker, VectorStore

TOPICS = ["tuition", "library", "housing", "professor"]


class FakeEmbedder:
    """One dimension per topic word, so "closest text" is easy to predict."""

    def __init__(self, *_):
        pass

    def encode(self, texts, **_):
        return np.array([[t.lower().count(w) for w in TOPICS] + [0.1] for t in texts], dtype=float)


class FakeGroq:
    """Records every request and returns a fixed answer."""

    def __init__(self, *_, **__):
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls.append(kwargs["messages"])
        message = SimpleNamespace(content="tuition")
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(rag_engine, "SentenceTransformer", FakeEmbedder)
    store = VectorStore(chroma_dir=str(tmp_path), collection_name="test")
    texts = [
        "tuition tuition rates for graduate students",
        "the library opens at eight",
        "housing near campus",
        "professor Khalid Kattan teaches discrete structures",
        "professor office hours and professor contacts",
    ]
    store.add_chunks([Chunk(t, f"https://example.edu/{i}", f"Page {i}", 0) for i, t in enumerate(texts)])
    return store


def test_chunks_overlap_and_cover_the_whole_page():
    words = [f"w{i}" for i in range(250)]
    chunks = TextChunker(chunk_size=100, overlap=20).chunk([Document("u", "", " ".join(words))])
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]
    assert {w for c in chunks for w in c.text.split()} == set(words)


def test_page_title_is_added_to_the_first_chunk_only():
    chunks = TextChunker(chunk_size=5, overlap=0).chunk([Document("u", "Khalid Kattan", "a b c d e f g")])
    assert chunks[0].text.startswith("Khalid Kattan\n")
    assert "Kattan" not in chunks[1].text


def test_semantic_search_finds_the_closest_page(store):
    assert "library" in store.query("library", top_k=1)[0].text


def test_a_name_is_found_by_keyword_even_when_other_pages_are_closer(store):
    hits = store.query("professor professor", top_k=2, keyword_text="What does Kattan teach?")
    assert "Kattan" in hits[0].text


def test_lowercase_names_are_found_too(store):
    hits = store.query("professor professor", top_k=2, keyword_text="what does kattan teach")
    assert "Kattan" in hits[0].text


def test_results_are_unique_and_limited_to_top_k(store):
    hits = store.query("professor", top_k=3, keyword_text="Who is Khalid Kattan?")
    assert len(hits) == 3
    assert len({h.text for h in hits}) == 3


def test_chat_answers_from_retrieved_text_and_remembers_the_turn(store, monkeypatch):
    monkeypatch.setattr(rag_engine, "Groq", FakeGroq)
    engine = RAGEngine(store)
    answer, chunks = engine.chat("How much is tuition?", top_k=1)
    system_prompt = engine.client.calls[-1][0]["content"]
    assert answer == "tuition"
    assert chunks[0].text in system_prompt
    assert "ONLY the provided context" in system_prompt
    assert [m["role"] for m in engine.conversation_history] == ["user", "assistant"]
    engine.reset_memory()
    assert engine.conversation_history == []


def test_memory_stops_growing(store, monkeypatch):
    monkeypatch.setattr(rag_engine, "Groq", FakeGroq)
    engine = RAGEngine(store)
    for _ in range(25):
        engine.chat("tuition?", top_k=1)
    assert len(engine.conversation_history) == 40
