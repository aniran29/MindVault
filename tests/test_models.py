import pytest

import brain
from brain import MindVaultError, pick_default_model


def test_prefers_llama31_over_other_models():
    assert pick_default_model(["mistral:latest", "llama3.1:latest"]) == "llama3.1:latest"


def test_matches_model_family_not_prefix():
    # "llama3.10" must not count as "llama3.1"
    assert pick_default_model(["llama3.10:latest", "mistral:7b"]) == "mistral:7b"


def test_falls_back_to_first_model():
    assert pick_default_model(["phi3:mini", "gemma:2b"]) == "phi3:mini"


def test_no_models_raises():
    with pytest.raises(MindVaultError, match="ollama pull"):
        pick_default_model([])


def test_vault_uses_preferred_model(vault):
    assert vault.model == "llama3.1:latest"


def test_refresh_keeps_current_model_if_still_installed(vault, monkeypatch):
    monkeypatch.setattr(brain, "list_ollama_models", lambda: ["llama3.1:latest", "phi3:mini"])
    assert vault.refresh_models() == ["llama3.1:latest", "phi3:mini"]
    assert vault.model == "llama3.1:latest"


def test_refresh_switches_model_when_current_was_removed(vault, monkeypatch):
    monkeypatch.setattr(brain, "list_ollama_models", lambda: ["mistral:latest"])
    vault.refresh_models()
    assert vault.model == "mistral:latest"


def test_refresh_with_no_models_left_makes_llm_raise(vault, monkeypatch):
    monkeypatch.setattr(brain, "list_ollama_models", lambda: [])
    vault.refresh_models()
    assert vault.model is None
    with pytest.raises(MindVaultError, match="No Ollama models"):
        vault.llm()


def test_llm_instances_are_reused(vault):
    assert vault.llm() is vault.llm("llama3.1:latest")
    assert vault.llm("mistral:latest") is not vault.llm()


def test_ollama_errors_become_mindvault_errors(monkeypatch):
    import requests

    def boom(*a, **k):
        raise requests.exceptions.ConnectionError("refused")

    monkeypatch.setattr(brain.requests, "get", boom)
    assert brain.is_ollama_running() is False
    with pytest.raises(MindVaultError, match="Could not list Ollama models"):
        brain.list_ollama_models()
