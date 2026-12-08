"""Tests for local embeddings and hybrid resume retrieval."""

from __future__ import annotations

import json

import numpy as np
import pytest

from agent.tools import ResumeChunk

from ingest.embeddings import (
    FastEmbedEncoder,
    normalize_vectors,
)

from ingest.retrieval import (
    HybridResumeIndex,
    load_resume_chunks,
    reciprocal_rank_fusion,
    tokenize,
)

from ingest.run_search import main


class FakeEmbedder:

    def __init__(
        self,
        *,
        fail_documents=False,
        fail_query=False,
        wrong_dimensions=False,
    ):

        self.fail_documents = fail_documents

        self.fail_query = fail_query

        self.wrong_dimensions = wrong_dimensions

        self.document_calls = 0

        self.query_calls = 0

    def _vector(self, text):

        text = text.lower()

        if any(
            word in text
            for word in (
                "rag",
                "faiss",
                "retrieval",
                "document",
            )
        ):

            return [1.0, 0.0, 0.0, 0.0]

        if any(
            word in text
            for word in (
                "mcp",
                "agent",
                "grounding",
                "fabricated",
                "hallucination",
            )
        ):

            return [0.0, 1.0, 0.0, 0.0]

        if any(
            word in text
            for word in (
                "fastapi",
                "backend",
                "endpoint",
                "server",
            )
        ):

            return [0.0, 0.0, 1.0, 0.0]

        return [0.0, 0.0, 0.0, 1.0]

    def embed_documents(self, texts):

        self.document_calls += 1

        if self.fail_documents:

            raise RuntimeError(
                "Simulated document failure."
            )

        return np.asarray(
            [
                self._vector(text)
                for text in texts
            ],
            dtype=np.float32,
        )

    def embed_query(self, query):

        self.query_calls += 1

        if self.fail_query:

            raise RuntimeError(
                "Simulated query failure."
            )

        if self.wrong_dimensions:

            return np.array(
                [1.0, 0.0],
                dtype=np.float32,
            )

        return np.asarray(
            self._vector(query),
            dtype=np.float32,
        )


@pytest.fixture
def chunks():

    return [
        ResumeChunk(
            id="c1",
            section="projects",
            text=(
                "Built a RAG pipeline using FAISS "
                "to process 2000 documents."
            ),
            is_claim=True,
        ),
        ResumeChunk(
            id="c2",
            section="projects",
            text=(
                "Developed an MCP agent and achieved "
                "45/45 correct evaluation results."
            ),
            is_claim=True,
        ),
        ResumeChunk(
            id="c3",
            section="experience",
            text=(
                "Implemented async FastAPI endpoints "
                "for backend services."
            ),
            is_claim=False,
        ),
        ResumeChunk(
            id="c4",
            section="skills",
            text="Python, SQL, Docker, Git",
            is_claim=False,
        ),
    ]


@pytest.fixture
def encoder():

    return FakeEmbedder()


@pytest.fixture
def index(chunks, encoder):

    return HybridResumeIndex(
        chunks,
        embedder=encoder,
    )


# ==============================================
# EMBEDDING NORMALIZATION
# ==============================================


def test_normalize_single_vector():

    vector = normalize_vectors(
        np.array([3.0, 4.0])
    )

    assert np.allclose(
        vector,
        [0.6, 0.8],
    )


def test_normalize_matrix():

    vectors = normalize_vectors(
        np.array(
            [
                [3.0, 4.0],
                [0.0, 2.0],
            ]
        )
    )

    assert np.allclose(
        np.linalg.norm(
            vectors,
            axis=1,
        ),
        [1.0, 1.0],
    )


@pytest.mark.parametrize(
    "vectors",
    [
        np.array([0.0, 0.0]),
        np.array([np.nan, 1.0]),
        np.array([np.inf, 1.0]),
        np.array([]),
        np.ones((2, 2, 2)),
    ],
)
def test_invalid_embeddings(vectors):

    with pytest.raises(ValueError):

        normalize_vectors(vectors)


def test_encoder_loads_lazily():

    encoder = FastEmbedEncoder()

    assert encoder._model is None


def test_empty_document_embeddings():

    encoder = FastEmbedEncoder()

    vectors = encoder.embed_documents([])

    assert vectors.shape == (0, 0)

    assert encoder._model is None


def test_empty_query_rejected():

    encoder = FastEmbedEncoder()

    with pytest.raises(ValueError):

        encoder.embed_query(" ")


# ==============================================
# TOKENIZATION
# ==============================================


def test_technical_tokens():

    tokens = tokenize(
        "Python, C++, C#, GPT-4, FAISS, FastAPI"
    )

    assert "python" in tokens

    assert "c++" in tokens

    assert "c#" in tokens

    assert "faiss" in tokens

    assert "fastapi" in tokens


def test_stopwords_removed():

    tokens = tokenize(
        "How did the candidate use Python?"
    )

    assert "how" not in tokens

    assert "candidate" not in tokens

    assert "python" in tokens


def test_plural_normalization():

    assert (
        tokenize("documents")
        == tokenize("document")
    )


def test_short_skill_tokens():

    tokens = tokenize(
        "C R Go AI ML"
    )

    assert tokens == {
        "c",
        "r",
        "go",
        "ai",
        "ml",
    }


# ==============================================
# RECIPROCAL RANK FUSION
# ==============================================


def test_rrf_combines_rankings():

    scores = reciprocal_rank_fusion(
        [
            [0, 1],
            [1, 2],
        ]
    )

    assert scores[1] > scores[0]

    assert scores[1] > scores[2]


def test_rrf_formula():

    scores = reciprocal_rank_fusion(
        [
            [0],
            [0],
        ]
    )

    assert scores[0] == pytest.approx(
        2 / 61
    )


def test_rrf_empty_rankings():

    assert reciprocal_rank_fusion(
        [[], []]
    ) == {}


def test_rrf_duplicate_not_counted_twice():

    scores = reciprocal_rank_fusion(
        [[0, 0]]
    )

    assert scores[0] == pytest.approx(
        1 / 61
    )


def test_rrf_invalid_constant():

    with pytest.raises(ValueError):

        reciprocal_rank_fusion(
            [[0]],
            rank_constant=0,
        )


# ==============================================
# INDEX INITIALIZATION
# ==============================================


def test_semantic_index_available(index):

    assert index.semantic_available

    assert index.embedding_dimensions == 4


def test_documents_embedded_once(
    index,
    encoder,
):

    index.search("RAG")

    index.search("MCP")

    index.search("FastAPI")

    assert encoder.document_calls == 1

    assert encoder.query_calls == 3


def test_empty_index():

    index = HybridResumeIndex(
        [],
        embedder=FakeEmbedder(),
    )

    assert not index.semantic_available

    assert index.search("Python") == []


def test_keyword_only_initialization(
    chunks,
    encoder,
):

    index = HybridResumeIndex(
        chunks,
        embedder=encoder,
        enable_semantic=False,
    )

    assert not index.semantic_available

    assert encoder.document_calls == 0


def test_duplicate_chunk_ids(chunks):

    with pytest.raises(ValueError):

        HybridResumeIndex(
            [chunks[0], chunks[0]],
            enable_semantic=False,
        )


# ==============================================
# RETRIEVAL
# ==============================================


def test_keyword_search(index):

    results = index.search(
        "FAISS",
        mode="keyword",
    )

    assert results[0]["chunk_id"] == "c1"


def test_semantic_search(index):

    results = index.search(
        "hallucination prevention",
        mode="semantic",
    )

    assert results[0]["chunk_id"] == "c2"


def test_hybrid_search(index):

    results = index.search(
        "MCP agent"
    )

    assert results[0]["chunk_id"] == "c2"


def test_search_result_schema(index):

    results = index.search("RAG")

    assert set(results[0]) == {
        "chunk_id",
        "section",
        "text",
        "is_claim",
    }


def test_optional_scores(index):

    results = index.search(
        "RAG",
        include_scores=True,
    )

    assert set(
        results[0]["scores"]
    ) == {
        "ranking",
        "keyword",
        "semantic",
    }


def test_section_filter(index):

    results = index.search(
        "FastAPI",
        sections=["experience"],
    )

    assert results

    assert all(
        result["section"] == "experience"
        for result in results
    )


def test_section_filter_case_insensitive(index):

    results = index.search(
        "FastAPI",
        sections=["EXPERIENCE"],
    )

    assert results

    assert results[0]["chunk_id"] == "c3"


def test_unknown_section(index):

    assert index.search(
        "RAG",
        sections=["unknown"],
    ) == []


def test_top_k_limit(index):

    results = index.search(
        "RAG MCP FastAPI Python",
        k=2,
    )

    assert len(results) <= 2


@pytest.mark.parametrize(
    "query",
    ["", " ", "the and of"],
)
def test_empty_search(index, query):

    assert index.search(query) == []


@pytest.mark.parametrize(
    "k",
    [0, -1, -10],
)
def test_non_positive_k(index, k):

    assert index.search(
        "Python",
        k=k,
    ) == []


def test_invalid_query_type(index):

    with pytest.raises(TypeError):

        index.search(None)


def test_invalid_k_type(index):

    with pytest.raises(TypeError):

        index.search(
            "Python",
            k=1.5,
        )


def test_invalid_search_mode(index):

    with pytest.raises(ValueError):

        index.search(
            "Python",
            mode="invalid",
        )


def test_query_length_limit(index):

    with pytest.raises(ValueError):

        index.search(
            "a" * 1001
        )


def test_no_keyword_match(index):

    results = index.search(
        "astronomy",
        mode="keyword",
    )

    assert results == []


def test_deterministic_ranking(index):

    first = index.search(
        "RAG MCP FastAPI"
    )

    second = index.search(
        "RAG MCP FastAPI"
    )

    assert first == second


# ==============================================
# CLAIM PRIORITIZATION
# ==============================================


def test_claim_boost_increases_score(index):

    normal = index.search(
        "RAG",
        include_scores=True,
    )

    boosted = index.search(
        "RAG",
        prioritize_claims=True,
        include_scores=True,
    )

    assert boosted[0]["is_claim"]

    assert (
        boosted[0]["scores"]["ranking"]
        > normal[0]["scores"]["ranking"]
    )


def test_claim_boost_does_not_add_unrelated_chunks(
    index,
):

    results = index.search(
        "FastAPI",
        mode="keyword",
        prioritize_claims=True,
    )

    assert results

    assert all(
        result["chunk_id"] == "c3"
        for result in results
    )


def test_claim_prioritization_changes_tie():

    chunks = [
        ResumeChunk(
            id="c1",
            section="projects",
            text="Built a RAG pipeline.",
            is_claim=False,
        ),
        ResumeChunk(
            id="c2",
            section="projects",
            text="Built a RAG pipeline.",
            is_claim=True,
        ),
    ]

    index = HybridResumeIndex(
        chunks,
        embedder=FakeEmbedder(),
    )

    normal = index.search(
        "RAG",
        mode="keyword",
    )

    boosted = index.search(
        "RAG",
        mode="keyword",
        prioritize_claims=True,
    )

    assert normal[0]["chunk_id"] == "c1"

    assert boosted[0]["chunk_id"] == "c2"


# ==============================================
# FALLBACK BEHAVIOR
# ==============================================


def test_document_embedding_failure(chunks):

    index = HybridResumeIndex(
        chunks,
        embedder=FakeEmbedder(
            fail_documents=True
        ),
    )

    assert not index.semantic_available

    assert index.semantic_error is not None

    results = index.search("FAISS")

    assert results[0]["chunk_id"] == "c1"


def test_query_embedding_failure(chunks):

    index = HybridResumeIndex(
        chunks,
        embedder=FakeEmbedder(
            fail_query=True
        ),
    )

    assert index.semantic_available

    results = index.search("MCP")

    assert results[0]["chunk_id"] == "c2"

    assert index.semantic_error is not None


def test_wrong_query_dimensions(chunks):

    index = HybridResumeIndex(
        chunks,
        embedder=FakeEmbedder(
            wrong_dimensions=True
        ),
    )

    results = index.search("FAISS")

    assert results[0]["chunk_id"] == "c1"

    assert index.semantic_error is not None


def test_semantic_only_does_not_fallback(
    chunks,
):

    index = HybridResumeIndex(
        chunks,
        embedder=FakeEmbedder(
            fail_query=True
        ),
    )

    assert index.search(
        "FAISS",
        mode="semantic",
    ) == []


def test_keyword_mode_skips_query_embedding(
    index,
    encoder,
):

    index.search(
        "FAISS",
        mode="keyword",
    )

    assert encoder.query_calls == 0


def test_similarity_threshold(chunks):

    index = HybridResumeIndex(
        chunks,
        embedder=FakeEmbedder(),
        min_similarity=0.9,
    )

    results = index.search(
        "RAG",
        mode="semantic",
    )

    assert len(results) == 1

    assert results[0]["chunk_id"] == "c1"


# ==============================================
# JSON LOADING
# ==============================================


def test_load_resume_json(tmp_path):

    path = tmp_path / "resume.json"

    path.write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "section": "skills",
                    "text": "Python",
                    "is_claim": False,
                }
            ]
        ),
        encoding="utf-8",
    )

    chunks = load_resume_chunks(path)

    assert len(chunks) == 1

    assert isinstance(
        chunks[0],
        ResumeChunk,
    )

    assert chunks[0].text == "Python"


def test_missing_claim_defaults_false(tmp_path):

    path = tmp_path / "resume.json"

    path.write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "section": "skills",
                    "text": "Python",
                }
            ]
        ),
        encoding="utf-8",
    )

    chunks = load_resume_chunks(path)

    assert chunks[0].is_claim is False


@pytest.mark.parametrize(
    "records",
    [
        {"id": "c1"},
        ["invalid"],
        [{"id": "c1"}],
        [
            {
                "id": "",
                "section": "skills",
                "text": "Python",
            }
        ],
        [
            {
                "id": "c1",
                "section": "skills",
                "text": "Python",
                "is_claim": "true",
            }
        ],
    ],
)
def test_invalid_resume_json(
    tmp_path,
    records,
):

    path = tmp_path / "resume.json"

    path.write_text(
        json.dumps(records),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_resume_chunks(path)


def test_duplicate_json_chunk_ids(tmp_path):

    path = tmp_path / "resume.json"

    record = {
        "id": "c1",
        "section": "skills",
        "text": "Python",
    }

    path.write_text(
        json.dumps(
            [record, record]
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):

        load_resume_chunks(path)


# ==============================================
# CLI TESTS
# ==============================================


def test_keyword_search_cli(
    tmp_path,
    capsys,
):

    path = tmp_path / "resume.json"

    path.write_text(
        json.dumps(
            [
                {
                    "id": "c1",
                    "section": "projects",
                    "text": "Built a RAG pipeline.",
                    "is_claim": False,
                }
            ]
        ),
        encoding="utf-8",
    )

    exit_code = main(
        [
            "RAG",
            "--resume",
            str(path),
            "--mode",
            "keyword",
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 0

    assert "KEYWORD SEARCH" in captured.out

    assert "c1" in captured.out

    assert (
        "Semantic available: False"
        in captured.out
    )


def test_cli_missing_resume(
    tmp_path,
    capsys,
):

    exit_code = main(
        [
            "Python",
            "--resume",
            str(
                tmp_path / "missing.json"
            ),
            "--mode",
            "keyword",
        ]
    )

    captured = capsys.readouterr()

    assert exit_code == 1

    assert (
        "Resume search failed"
        in captured.err
    )