"""Find the passages of the knowledge base that are closest to a question."""

from dataclasses import dataclass

import chromadb
from chromadb.errors import NotFoundError

from opspilot import config
from opspilot.embeddings import embed_texts


class IndexMissing(RuntimeError):
    """The documents have not been indexed yet."""


@dataclass(frozen=True)
class Passage:
    source: str  # filename, used as the citation
    text: str
    score: float  # cosine similarity to the question, higher is closer


def _collection():
    client = chromadb.PersistentClient(path=str(config.CHROMA_DIR))
    try:
        collection = client.get_collection(config.CHROMA_COLLECTION)
    except NotFoundError:
        raise IndexMissing("No index yet. Run `opspilot ingest` first.") from None
    if collection.count() == 0:
        raise IndexMissing("The index is empty. Add .md files and run `opspilot ingest`.")
    return collection


def count_passages() -> int:
    """How many passages are indexed; 0 when nothing has been ingested."""
    try:
        return _collection().count()
    except IndexMissing:
        return 0


def retrieve(question: str, top_k: int = config.TOP_K) -> list[Passage]:
    """The top_k closest passages, best first."""
    collection = _collection()
    found = collection.query(
        query_embeddings=embed_texts([question]),
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )
    return [
        Passage(source=meta["source"], text=text, score=1 - distance)
        for text, meta, distance in zip(
            found["documents"][0], found["metadatas"][0], found["distances"][0], strict=True
        )
    ]
