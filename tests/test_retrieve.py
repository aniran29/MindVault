import pytest

import brain
from brain import Turn, TOP_K, SIMILARITY_CUTOFF

NOTES = """Storage:
- chromadb keeps the vector embeddings on disk
Hardware:
- the laptop gpu is an nvidia rtx card
Cooking:
- boil pasta in salted water for nine minutes
"""


@pytest.fixture
def indexed(vault, data_dir):
    (data_dir / "notes.txt").write_text(NOTES, encoding="utf-8")
    vault.sync()
    return vault


def test_finds_the_matching_note(indexed):
    sources = indexed.retrieve("how long to boil pasta")
    assert sources[0].text == "Cooking: - boil pasta in salted water for nine minutes"
    assert sources[0].file == "notes.txt"


def test_results_are_ranked_and_above_cutoff(indexed):
    sources = indexed.retrieve("which gpu does the laptop have")
    scores = [s.score for s in sources]
    assert scores == sorted(scores, reverse=True)
    assert all(SIMILARITY_CUTOFF <= s <= 1.0 for s in scores)
    assert len(sources) <= TOP_K


def test_unrelated_question_returns_nothing(indexed):
    assert indexed.retrieve("capital of france") == []


def test_follow_up_uses_previous_question(indexed):
    history = [Turn("user", "where are vector embeddings kept"), Turn("assistant", "On disk.")]
    assert indexed.retrieve("which database?") == []  # alone it matches nothing
    sources = indexed.retrieve("which database?", history)
    assert sources and "chromadb" in sources[0].text


def test_follow_up_never_displaces_direct_hits(indexed):
    history = [Turn("user", "which gpu does the laptop have"), Turn("assistant", "An RTX card.")]
    direct = indexed.retrieve("boil pasta")
    with_history = indexed.retrieve("boil pasta", history)
    assert with_history[:len(direct)] == direct
    texts = [s.text for s in with_history]
    assert len(texts) == len(set(texts))  # no duplicates across the two searches


def test_stream_answer_puts_sources_in_system_prompt(indexed, monkeypatch):
    sent = {}

    class FakeLLM:
        def stream_chat(self, messages):
            sent["messages"] = messages

            class Chunk:
                delta = "ok"
            yield Chunk()

    monkeypatch.setattr(indexed, "llm", lambda model=None: FakeLLM())
    sources = indexed.retrieve("how long to boil pasta")
    history = [Turn("user", "hi"), Turn("assistant", "hello")]
    assert "".join(indexed.stream_answer("how long?", sources, history)) == "ok"

    roles = [m.role.value for m in sent["messages"]]
    assert roles == ["system", "user", "assistant", "user"]
    assert "boil pasta" in sent["messages"][0].content
    assert sent["messages"][-1].content == "how long?"


def test_stream_answer_without_sources_uses_plain_prompt(indexed, monkeypatch):
    sent = {}

    class FakeLLM:
        def stream_chat(self, messages):
            sent["system"] = messages[0].content
            return iter(())

    monkeypatch.setattr(indexed, "llm", lambda model=None: FakeLLM())
    list(indexed.stream_answer("capital of france", []))
    assert sent["system"] == brain.SYSTEM_PROMPT
