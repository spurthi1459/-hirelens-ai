"""Regression tests for resume retrieval quality."""

from __future__ import annotations

import numpy as np
import pytest

from agent.tools import ResumeChunk

from ingest.retrieval import (
    DEFAULT_MIN_SIMILARITY,
    HybridResumeIndex,
    tokenize,
)


class ControlledEmbedder:
    """Deterministic embeddings for ranking tests."""

    def __init__(
        self,
        document_vectors,
        query_vector,
    ):
        self.document_vectors = np.asarray(
            document_vectors,
            dtype=np.float32,
        )

        self.query_vector = np.asarray(
            query_vector,
            dtype=np.float32,
        )

    def embed_documents(self, texts):
        return self.document_vectors.copy()

    def embed_query(self, query):
        return self.query_vector.copy()


# ==============================================
# STOPWORD REGRESSION TESTS
# ==============================================


@pytest.mark.parametrize(
    "word",
    [
        "without",
        "into",
        "everything",
        "something",
        "anything",
        "through",
        "across",
        "using",
    ],
)
def test_conversational_stopwords(word):
    assert tokenize(word) == set()


def test_technical_query_preserved():
    tokens = tokenize(
        "Processing massive datasets without "
        "loading everything into memory"
    )

    assert tokens == {
        "processing",
        "massive",
        "dataset",
        "loading",
        "memory",
    }


def test_technical_terms_not_removed():
    tokens = tokenize(
        "Python generators memory streaming FastAPI"
    )

    assert tokens == {
        "python",
        "generator",
        "memory",
        "streaming",
        "fastapi",
    }


def test_conversational_overlap_not_retrieved():
    chunks = [
        ResumeChunk(
            id="c1",
            section="projects",
            text=(
                "Built an MCP agent without "
                "an agent framework."
            ),
            is_claim=True,
        ),
        ResumeChunk(
            id="c2",
            section="projects",
            text=(
                "Integrated Gemini into IoT workflows."
            ),
            is_claim=False,
        ),
    ]

    index = HybridResumeIndex(
        chunks,
        enable_semantic=False,
    )

    results = index.search(
        "Processing massive datasets without "
        "loading everything into memory",
        mode="keyword",
    )

    assert results == []


# ==============================================
# SIMILARITY THRESHOLD REGRESSION TESTS
# ==============================================


def test_default_similarity_threshold():
    assert DEFAULT_MIN_SIMILARITY == 0.64


def test_irrelevant_semantic_result_rejected():
    chunks = [
        ResumeChunk(
            id="c1",
            section="projects",
            text="Built an MCP agent.",
            is_claim=True,
        )
    ]

    encoder = ControlledEmbedder(
        document_vectors=[[1.0, 0.0]],
        query_vector=[0.60, 0.80],
    )

    index = HybridResumeIndex(
        chunks,
        embedder=encoder,
    )

    assert index.search(
        "Marine biology",
        mode="semantic",
    ) == []

    assert index.search(
        "Marine biology",
        mode="hybrid",
    ) == []


def test_relevant_semantic_result_retained():
    chunks = [
        ResumeChunk(
            id="c1",
            section="projects",
            text="Built a document retrieval pipeline.",
            is_claim=False,
        )
    ]

    encoder = ControlledEmbedder(
        document_vectors=[[1.0, 0.0]],
        query_vector=[
            0.75,
            np.sqrt(1.0 - 0.75 ** 2),
        ],
    )

    index = HybridResumeIndex(
        chunks,
        embedder=encoder,
    )

    results = index.search(
        "Knowledge lookup",
        mode="semantic",
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "c1"


def test_custom_threshold_still_supported():
    chunks = [
        ResumeChunk(
            id="c1",
            section="projects",
            text="Built a document retrieval pipeline.",
            is_claim=False,
        )
    ]

    encoder = ControlledEmbedder(
        document_vectors=[[1.0, 0.0]],
        query_vector=[0.60, 0.80],
    )

    index = HybridResumeIndex(
        chunks,
        embedder=encoder,
        min_similarity=0.50,
    )

    results = index.search(
        "Knowledge lookup",
        mode="semantic",
    )

    assert len(results) == 1


# ==============================================
# HYBRID RANKING REGRESSION TESTS
# ==============================================


def test_semantic_result_wins_equal_rrf_score():
    chunks = [
        ResumeChunk(
            id="c1",
            section="projects",
            text="Implemented a memory dashboard.",
            is_claim=False,
        ),
        ResumeChunk(
            id="c2",
            section="projects",
            text="Processed 50GB files using generators.",
            is_claim=False,
        ),
    ]

    encoder = ControlledEmbedder(
        document_vectors=[
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        query_vector=[0.0, 1.0],
    )

    index = HybridResumeIndex(
        chunks,
        embedder=encoder,
    )

    results = index.search(
        "Memory",
        include_scores=True,
    )

    assert len(results) == 2

    assert results[0]["chunk_id"] == "c2"
    assert results[1]["chunk_id"] == "c1"

    assert (
        results[0]["scores"]["ranking"]
        == results[1]["scores"]["ranking"]
    )


def test_hybrid_tie_breaking_uses_semantic_score():
    scores = {
        0: 0.02,
        1: 0.02,
    }

    semantic_scores = {
        0: 0.65,
        1: 0.80,
    }

    ranked = HybridResumeIndex._rank_hybrid(
        scores,
        semantic_scores,
    )

    assert ranked == [1, 0]


def test_hybrid_tie_breaking_preserves_rrf_priority():
    scores = {
        0: 0.03,
        1: 0.02,
    }

    semantic_scores = {
        0: 0.65,
        1: 0.90,
    }

    ranked = HybridResumeIndex._rank_hybrid(
        scores,
        semantic_scores,
    )

    assert ranked == [0, 1]


def test_hybrid_tie_without_semantic_evidence():
    ranked = HybridResumeIndex._rank_hybrid(
        {
            0: 0.02,
            1: 0.02,
        },
        {},
    )

    assert ranked == [0, 1]


def test_hybrid_tie_with_equal_semantic_scores():
    ranked = HybridResumeIndex._rank_hybrid(
        {
            0: 0.02,
            1: 0.02,
        },
        {
            0: 0.75,
            1: 0.75,
        },
    )

    assert ranked == [0, 1]