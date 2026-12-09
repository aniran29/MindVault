import hashlib
import math
import os
import re
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import brain  # noqa: E402


class FakeEmbedding:
    """Deterministic bag-of-words embedding: texts sharing words are close, texts
    sharing none are far apart. Unit-length, like all-MiniLM-L6-v2's output."""

    dim = 512

    def _embed(self, text):
        vec = [0.0] * self.dim
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]

    def get_text_embedding_batch(self, texts):
        return [self._embed(t) for t in texts]

    def get_query_embedding(self, text):
        return self._embed(text)


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data"
    d.mkdir()
    return d


@pytest.fixture
def vault(tmp_path, data_dir):
    return brain.MindVault(
        models=["mistral:latest", "llama3.1:latest"],
        data_dir=str(data_dir),
        persist_dir=str(tmp_path / "db"),
        embed_model=FakeEmbedding(),
        log=lambda msg: None,
    )
