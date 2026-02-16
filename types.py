from typing import TypedDict


class CorpusEntry(TypedDict):
    url: str
    timestamp: str
    text: str
    sentyment: str
    styl: str
    domain: str
    author: str


class RetrievalResult(TypedDict):
    id: int
    score: float
    elastic_score: float
    qdrant_score: float
