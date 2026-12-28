import re
import zlib

import pytest

from opspilot import config
from opspilot.ingestion import ingest
from opspilot.rag import retrieve

FILLER = set(  # words too common to say what a text is about
    re.findall(
        r"\w+", "a an and are at be by can do for have how i in is it my of on or the to we what"
    )
)


def word_vectors(texts):
    """Stand-in for the embedding model: texts that share words are close."""
    vectors = []
    for text in texts:
        vector = [0.0] * 512
        for word in set(re.findall(r"[a-z0-9]+", text.lower())) - FILLER:
            vector[zlib.crc32(word.encode()) % 512] += 1.0
        length = sum(v * v for v in vector) ** 0.5 or 1.0
        vectors.append([v / length for v in vector] if any(vector) else [1.0] + [0.0] * 511)
    return vectors


@pytest.fixture
def kb(tmp_path, monkeypatch):
    """An empty documents folder with its own index."""
    folder = tmp_path / "kb"
    folder.mkdir()
    monkeypatch.setattr(config, "CHROMA_DIR", tmp_path / "chroma")
    monkeypatch.setattr(config, "MIN_SIMILARITY", 0.1)
    monkeypatch.setattr(config, "GEMINI_API_KEY", None)
    monkeypatch.setattr(ingest, "embed_texts", word_vectors)
    monkeypatch.setattr(retrieve, "embed_texts", word_vectors)
    return folder


@pytest.fixture
def index(kb):
    def run():
        return ingest.build_index(ingest.chunk_documents(ingest.load_documents(kb)))

    return run
