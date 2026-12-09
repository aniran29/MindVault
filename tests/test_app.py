"""GUI tests: run app.py in Streamlit's test harness with a fake MindVault."""
import os

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

import brain
from brain import Source, SyncStats

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "app.py")


class FakeVault:
    def __init__(self, data_dir, models=("llama3.1:latest",), sources=()):
        self.data_dir = str(data_dir)
        self.models = list(models)
        self.model = self.models[0] if self.models else None
        self.device = "cpu"
        self.unreadable = []
        self.sources = list(sources)
        self.asked = []

    def sync(self):
        return SyncStats()

    def chunk_counts(self):
        return {"notes.txt": 3}

    def refresh_models(self):
        return self.models

    def retrieve(self, query, history=()):
        return self.sources

    def stream_answer(self, query, sources, history=(), model=None):
        self.asked.append((query, model, len(history)))
        yield "Paris"


@pytest.fixture
def run_app(monkeypatch, data_dir):
    def run(fake):
        st.cache_resource.clear()  # get_vault() is cached across runs
        monkeypatch.setattr(brain, "MindVault", lambda **kwargs: fake)
        at = AppTest.from_file(APP, default_timeout=30)
        at.run()
        assert not at.exception
        return at

    return run


def test_sidebar_shows_model_and_documents(run_app, data_dir):
    at = run_app(FakeVault(data_dir))
    assert at.sidebar.selectbox[0].value == "llama3.1:latest"
    assert any("notes.txt" in m.value for m in at.sidebar.markdown)
    assert not at.chat_input[0].disabled


def test_chat_answer_and_sources(run_app, data_dir):
    fake = FakeVault(data_dir, sources=[Source("notes.txt", "# Heading *bold*", 0.8)])
    at = run_app(fake)
    at.chat_input[0].set_value("capital of france?").run()
    assert not at.exception
    assert any(m.value == "Paris" for m in at.chat_message[1].markdown)
    assert fake.asked == [("capital of france?", "llama3.1:latest", 0)]
    # note text is escaped so Markdown in notes is shown literally
    assert any(c.value == r"\# Heading \*bold\*" for c in at.caption)

    at.chat_input[0].set_value("and germany?").run()
    assert fake.asked[-1][2] == 2  # the first exchange is passed as history


def test_answer_without_sources_says_so(run_app, data_dir):
    at = run_app(FakeVault(data_dir))
    at.chat_input[0].set_value("hello").run()
    assert any("No matching notes" in c.value for c in at.caption)


def test_no_models_disables_chat(run_app, data_dir):
    at = run_app(FakeVault(data_dir, models=()))
    assert len(at.sidebar.selectbox) == 0
    assert any("No models installed" in w.value for w in at.sidebar.warning)
    assert at.chat_input[0].disabled


def test_unreadable_files_are_shown(run_app, data_dir):
    fake = FakeVault(data_dir)
    fake.unreadable = ["scan.pdf"]
    at = run_app(fake)
    assert any("scan.pdf" in w.value for w in at.sidebar.warning)


def test_setup_error_is_shown(monkeypatch):
    st.cache_resource.clear()

    def fail(**kwargs):
        raise brain.MindVaultError("No Ollama models installed. Run: ollama pull llama3.1")

    monkeypatch.setattr(brain, "MindVault", fail)
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    assert "ollama pull" in at.error[0].value
    assert len(at.chat_input) == 0
