"""
conftest.py — Shared pytest fixtures for unit & integration tests.

Strategy:
- The Groq client and SentenceTransformer are mocked at import time
  so tests never make real network calls or load the ~90MB model.
- A pre-built FAISS index (tiny, 384-dim) is injected into state
  for endpoint tests that need a "warmed-up" server.
"""

import sys
import types
import numpy as np
import pytest

# ---------------------------------------------------------------------------
# 1.  Stub heavy third-party modules BEFORE demo.py is imported
# ---------------------------------------------------------------------------

# --- groq stub ---
groq_mod = types.ModuleType("groq")

class _FakeChoice:
    class _Msg:
        content = "Mocked LLM answer."
    message = _Msg()

class _FakeCompletion:
    choices = [_FakeChoice()]

class _FakeGroqClient:
    class chat:
        class completions:
            @staticmethod
            def create(**kwargs):
                return _FakeCompletion()

groq_mod.Groq = lambda api_key=None: _FakeGroqClient()
sys.modules.setdefault("groq", groq_mod)

# --- sentence_transformers stub ---
st_mod = types.ModuleType("sentence_transformers")

class _FakeSentenceTransformer:
    def __init__(self, model_name):
        self.dim = 384

    def encode(self, texts, **kwargs):
        n = len(texts) if hasattr(texts, "__len__") else 1
        return np.random.rand(n, self.dim).astype("float32")

st_mod.SentenceTransformer = _FakeSentenceTransformer
sys.modules.setdefault("sentence_transformers", st_mod)

# --- faiss stub (only if faiss is unavailable) ---
try:
    import faiss  # noqa: F401
except ImportError:
    faiss_mod = types.ModuleType("faiss")

    class _FakeIndex:
        def __init__(self, dim):
            self.dim = dim
            self._data = []
            self.ntotal = 0

        def add(self, vecs):
            self._data.append(vecs)
            self.ntotal += len(vecs)

        def search(self, query, k):
            n = min(k, self.ntotal)
            distances = np.zeros((1, n), dtype="float32")
            indices = np.arange(n, dtype="int64").reshape(1, n)
            return distances, indices

    faiss_mod.IndexFlatL2 = _FakeIndex
    sys.modules.setdefault("faiss", faiss_mod)

# ---------------------------------------------------------------------------
# 2.  Set required env variable so demo.py doesn't raise on import
# ---------------------------------------------------------------------------
import os
os.environ.setdefault("GROQ_API_KEY", "test-key-not-real")

# ---------------------------------------------------------------------------
# 3.  Now import the app
# ---------------------------------------------------------------------------
from demo import app, state, embed_model  # noqa: E402  (must be after stubs)
from fastapi.testclient import TestClient  # noqa: E402

# ---------------------------------------------------------------------------
# 4.  Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def client():
    """TestClient wrapping the FastAPI app (session-scoped = created once)."""
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture()
def warm_state():
    """
    Inject a small, valid FAISS index + URL list into global state so that
    /ask doesn't return 503.  Cleans up after each test.
    """
    import faiss as _faiss

    sample_urls = [
        "https://www.bdu.ac.in/departments/",
        "https://www.bdu.ac.in/courses/",
        "https://www.bdu.ac.in/admissions/",
        "https://www.bdu.ac.in/faculty/",
    ]
    embeddings = embed_model.encode(sample_urls).astype("float32")
    dim = embeddings.shape[1]
    idx = _faiss.IndexFlatL2(dim)
    idx.add(embeddings)

    # Inject
    state.index = idx
    state.urls = sample_urls
    state.last_updated = "2026-01-01 00:00:00"
    state.is_indexing = False
    state.cache = {}

    yield state

    # Teardown — reset to blank
    state.index = None
    state.urls = []
    state.cache = {}
    state.last_updated = "Never"
    state.is_indexing = False
