"""Hybrid keyword and semantic resume retrieval."""

from __future__ import annotations

import json
import logging
import math
import re

from pathlib import Path
from typing import Sequence

import numpy as np

from agent.tools import ResumeChunk

from ingest.embeddings import (
    Embedder,
    FastEmbedEncoder,
    normalize_vectors,
)


logger = logging.getLogger(__name__)

DEFAULT_RRF_K = 60
DEFAULT_MIN_SIMILARITY = 0.64
DEFAULT_CLAIM_BOOST = 0.10

MAX_QUERY_CHARS = 1000
MAX_INDEX_CHUNKS = 300
MAX_INDEX_FILE_BYTES = 2 * 1024 * 1024


STOPWORDS = {
    "a", "an", "the", "of", "and",
    "or", "to", "in", "on", "for",
    "with", "by", "at", "is", "are",
    "was", "were", "i", "me", "my",
    "we", "you", "your", "it", "this",
    "that", "how", "what", "about",
    "did", "do", "does", "has", "have",
    "had", "can", "could", "would",
    "should", "please", "tell",
    "explain", "describe", "candidate",
    "resume", "their", "they",
    "which", "where", "when",

    # Conversational and structural words.
    "without", "within", "into",
    "everything", "something", "anything",
    "nothing", "all", "any", "some",
    "each", "every", "both",
    "from", "through", "across",
    "during", "while", "before", "after",
    "there", "here", "then",
    "them", "these", "those",
    "been", "being", "be",
    "also", "just", "very",
    "really", "more", "most",
    "much", "many", "such",
    "using", "used", "use",
}


TOKEN_RE = re.compile(
    r"[a-z0-9]+(?:[.+#][a-z0-9]*)*",
    re.IGNORECASE,
)


def tokenize(text: str) -> set[str]:
    """Extract technical search terms."""

    tokens = set()

    for token in TOKEN_RE.findall(text.casefold()):
        token = token.rstrip(".")

        if not token or token in STOPWORDS:
            continue

        if (
            token.endswith("s")
            and len(token) > 4
            and not token.endswith(("ss", "us", "is"))
        ):
            token = token[:-1]

        if token not in STOPWORDS:
            tokens.add(token)

    return tokens


def load_resume_chunks(
    path: str | Path,
) -> list[ResumeChunk]:
    """Load and validate generated resume JSON."""

    path = Path(path)

    if path.stat().st_size > MAX_INDEX_FILE_BYTES:
        raise ValueError(
            "Resume JSON exceeds the supported size."
        )

    with path.open(encoding="utf-8-sig") as file:
        records = json.load(file)

    if not isinstance(records, list):
        raise ValueError(
            "Resume JSON must contain a list of chunks."
        )

    if len(records) > MAX_INDEX_CHUNKS:
        raise ValueError(
            "Resume exceeds the supported chunk count."
        )

    chunks = []
    seen = set()

    for record in records:
        if not isinstance(record, dict):
            raise ValueError(
                "Each resume chunk must be an object."
            )

        required = {"id", "section", "text"}

        if not required.issubset(record):
            raise ValueError(
                "Resume chunk is missing required fields."
            )

        chunk_id = record["id"]
        section = record["section"]
        text = record["text"]
        claim = record.get("is_claim", False)

        if any(
            not isinstance(value, str)
            or not value.strip()
            for value in (chunk_id, section, text)
        ):
            raise ValueError(
                "Resume chunk fields must be non-empty strings."
            )

        if type(claim) is not bool:
            raise ValueError(
                "is_claim must be a boolean."
            )

        if chunk_id in seen:
            raise ValueError(
                "Duplicate resume chunk ID."
            )

        seen.add(chunk_id)

        chunks.append(
            ResumeChunk(
                id=chunk_id,
                section=section,
                text=text,
                is_claim=claim,
            )
        )

    return chunks


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[int]],
    *,
    rank_constant: int = DEFAULT_RRF_K,
) -> dict[int, float]:
    """Combine ranked result lists using RRF."""

    if (
        type(rank_constant) is not int
        or rank_constant < 1
    ):
        raise ValueError(
            "Rank constant must be a positive integer."
        )

    scores = {}

    for ranking in rankings:
        seen = set()

        for rank, index in enumerate(ranking, start=1):
            if index in seen:
                continue

            seen.add(index)

            scores[index] = (
                scores.get(index, 0.0)
                + 1.0 / (rank_constant + rank)
            )

    return scores


class HybridResumeIndex:
    """In-memory hybrid resume search.

    Implements the existing ResumeIndex protocol.

    Semantic failures degrade to keyword search
    without interrupting the interview.
    """

    def __init__(
        self,
        chunks: Sequence[ResumeChunk],
        *,
        embedder: Embedder | None = None,
        enable_semantic: bool = True,
        min_similarity: float = DEFAULT_MIN_SIMILARITY,
        rank_constant: int = DEFAULT_RRF_K,
        claim_boost: float = DEFAULT_CLAIM_BOOST,
    ):

        if not -1.0 <= min_similarity <= 1.0:
            raise ValueError(
                "Minimum similarity must be between -1 and 1."
            )

        if (
            type(rank_constant) is not int
            or rank_constant < 1
        ):
            raise ValueError(
                "Rank constant must be a positive integer."
            )

        if not 0.0 <= claim_boost <= 1.0:
            raise ValueError(
                "Claim boost must be between 0 and 1."
            )

        self.chunks = [
            ResumeChunk(
                id=chunk.id,
                section=chunk.section,
                text=chunk.text,
                is_claim=chunk.is_claim,
            )
            for chunk in chunks
        ]

        if len(self.chunks) > MAX_INDEX_CHUNKS:
            raise ValueError(
                "Resume exceeds the supported chunk count."
            )

        ids = [chunk.id for chunk in self.chunks]

        if len(ids) != len(set(ids)):
            raise ValueError(
                "Duplicate resume chunk IDs."
            )

        self.min_similarity = min_similarity
        self.rank_constant = rank_constant
        self.claim_boost = claim_boost

        self._tokens = [
            tokenize(chunk.text)
            for chunk in self.chunks
        ]

        self._idf = self._build_idf()
        self._embedder = embedder
        self._vectors = None
        self.semantic_error = None

        if enable_semantic and self.chunks:
            if self._embedder is None:
                self._embedder = FastEmbedEncoder()

            self._initialize_embeddings()

    @property
    def semantic_available(self) -> bool:
        return self._vectors is not None

    @property
    def embedding_dimensions(self) -> int:
        if self._vectors is None:
            return 0

        return int(self._vectors.shape[1])

    def _build_idf(self) -> dict[str, float]:
        """Calculate inverse document frequency."""

        frequencies = {}

        for tokens in self._tokens:
            for token in tokens:
                frequencies[token] = (
                    frequencies.get(token, 0) + 1
                )

        count = len(self.chunks)

        return {
            token: (
                math.log(
                    (count + 1) / (frequency + 1)
                )
                + 1.0
            )
            for token, frequency in frequencies.items()
        }

    def _initialize_embeddings(self) -> None:
        """Generate document embeddings once."""

        try:
            vectors = self._embedder.embed_documents(
                [chunk.text for chunk in self.chunks]
            )

            vectors = np.asarray(
                vectors,
                dtype=np.float32,
            )

            if (
                vectors.ndim != 2
                or vectors.shape[0] != len(self.chunks)
            ):
                raise ValueError(
                    "Document embedding count mismatch."
                )

            self._vectors = normalize_vectors(vectors)

        except Exception as exc:
            self._vectors = None
            self.semantic_error = type(exc).__name__

            logger.warning(
                "Semantic index initialization failed: %s. "
                "Using keyword retrieval.",
                self.semantic_error,
            )

    def _eligible_indices(
        self,
        sections: Sequence[str] | None,
    ) -> list[int]:

        if sections is None:
            return list(range(len(self.chunks)))

        if isinstance(sections, str):
            sections = [sections]

        allowed = {
            section.strip().casefold()
            for section in sections
        }

        return [
            index
            for index, chunk in enumerate(self.chunks)
            if chunk.section.casefold() in allowed
        ]

    def _keyword_scores(
        self,
        query: str,
        eligible: Sequence[int],
    ) -> dict[int, float]:
        """Calculate IDF-weighted keyword overlap."""

        query_tokens = tokenize(query)

        if not query_tokens:
            return {}

        scores = {}

        for index in eligible:
            overlap = query_tokens & self._tokens[index]

            if not overlap:
                continue

            scores[index] = sum(
                self._idf.get(token, 1.0)
                for token in sorted(overlap)
            )

        return scores

    def _semantic_scores(
        self,
        query: str,
        eligible: Sequence[int],
    ) -> dict[int, float]:
        """Calculate cosine similarity."""

        if not self.semantic_available:
            return {}

        try:
            vector = self._embedder.embed_query(query)
            vector = normalize_vectors(vector)

            if (
                vector.ndim != 1
                or vector.shape[0]
                != self.embedding_dimensions
            ):
                raise ValueError(
                    "Query embedding dimensions mismatch."
                )

            similarities = np.clip(
                self._vectors @ vector,
                -1.0,
                1.0,
            )

            self.semantic_error = None

            return {
                index: float(similarities[index])
                for index in eligible
                if similarities[index] >= self.min_similarity
            }

        except Exception as exc:
            self.semantic_error = type(exc).__name__

            logger.warning(
                "Semantic query failed: %s. "
                "Using keyword retrieval.",
                self.semantic_error,
            )

            return {}

    @staticmethod
    def _rank(
        scores: dict[int, float],
    ) -> list[int]:
        """Rank scores deterministically."""

        return sorted(
            scores,
            key=lambda index: (
                -scores[index],
                index,
            ),
        )

    @staticmethod
    def _rank_hybrid(
        scores: dict[int, float],
        semantic_scores: dict[int, float],
    ) -> list[int]:
        """Resolve equal hybrid scores using semantic evidence."""

        return sorted(
            scores,
            key=lambda index: (
                -scores[index],
                -semantic_scores.get(index, -2.0),
                index,
            ),
        )

    def search(
        self,
        query: str,
        k: int = 3,
        *,
        mode: str = "hybrid",
        sections: Sequence[str] | None = None,
        prioritize_claims: bool = False,
        include_scores: bool = False,
    ) -> list[dict]:

        if not isinstance(query, str):
            raise TypeError(
                "Query must be a string."
            )

        if type(k) is not int:
            raise TypeError(
                "k must be an integer."
            )

        if mode not in {"hybrid", "keyword", "semantic"}:
            raise ValueError(
                "Invalid retrieval mode."
            )

        query = query.strip()

        if not query or k <= 0 or not self.chunks:
            return []

        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(
                "Search query exceeds the supported length."
            )

        if not tokenize(query):
            return []

        eligible = self._eligible_indices(sections)

        if not eligible:
            return []

        keyword_scores = {}
        semantic_scores = {}

        if mode in {"keyword", "hybrid"}:
            keyword_scores = self._keyword_scores(
                query,
                eligible,
            )

        if mode in {"semantic", "hybrid"}:
            semantic_scores = self._semantic_scores(
                query,
                eligible,
            )

        if mode == "keyword":
            scores = dict(keyword_scores)

        elif mode == "semantic":
            # Explicit semantic searches do not
            # silently become keyword searches.
            scores = dict(semantic_scores)

        else:
            keyword_ranking = self._rank(keyword_scores)
            semantic_ranking = self._rank(semantic_scores)

            scores = reciprocal_rank_fusion(
                [keyword_ranking, semantic_ranking],
                rank_constant=self.rank_constant,
            )

        # Only boost chunks already retrieved.
        if prioritize_claims:
            for index in scores:
                if self.chunks[index].is_claim:
                    scores[index] *= 1.0 + self.claim_boost

        if mode == "hybrid":
            ranked = self._rank_hybrid(
                scores,
                semantic_scores,
            )
        else:
            ranked = self._rank(scores)

        results = []

        for index in ranked[:k]:
            chunk = self.chunks[index]

            result = {
                "chunk_id": chunk.id,
                "section": chunk.section,
                "text": chunk.text,
                "is_claim": chunk.is_claim,
            }

            if include_scores:
                result["scores"] = {
                    "ranking": round(
                        scores[index],
                        6,
                    ),
                    "keyword": round(
                        keyword_scores.get(index, 0.0),
                        6,
                    ),
                    "semantic": (
                        round(semantic_scores[index], 6)
                        if index in semantic_scores
                        else None
                    ),
                }

            results.append(result)

        return results