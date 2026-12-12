"""Shared test fixtures.

The fake encoders replace the downloaded models so tests run offline in seconds. They test
the code paths, not search quality (use evaluation/evaluate.py for that).
"""
from __future__ import annotations

import hashlib
import math
import re

import pytest
from qdrant_client import QdrantClient, models

from evaluation.make_sample_pdf import build
from src.config import Settings
from src.qdrant_db import QdrantStore


def _tokens(text: str) -> list[str]:
    stop = {"the", "a", "an", "of", "is", "to", "and", "in", "what", "does"}
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in stop]


def _bucket(token: str, size: int) -> int:
    return int(hashlib.md5(token.encode()).hexdigest(), 16) % size


class FakeDense:
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        vector = [0.0] * 384
        for token in _tokens(text):
            vector[_bucket(token, 384)] += 1.0
        norm = math.sqrt(sum(v * v for v in vector)) or 1.0
        return [v / norm for v in vector]


class FakeSparse:
    def embed_documents(self, texts):
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text):
        counts: dict[int, float] = {}
        for token in _tokens(text):
            index = _bucket(token, 2**31)
            counts[index] = counts.get(index, 0.0) + 1.0
        return models.SparseVector(indices=list(counts), values=list(counts.values()))


@pytest.fixture
def settings():
    return Settings()


@pytest.fixture
def store():
    return QdrantStore("unused", client=QdrantClient(":memory:"))


@pytest.fixture
def dense():
    return FakeDense()


@pytest.fixture
def sparse():
    return FakeSparse()


@pytest.fixture(scope="session")
def sample_pdf(tmp_path_factory):
    return build(tmp_path_factory.mktemp("pdf") / "sample_handbook.pdf").read_bytes()
