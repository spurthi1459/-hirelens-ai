"""Resume retrieval adapter for the interview agent."""

from __future__ import annotations

import logging
from pathlib import Path

from ingest.embeddings import Embedder
from ingest.retrieval import (
    HybridResumeIndex,
    MAX_QUERY_CHARS,
    load_resume_chunks,
)


logger = logging.getLogger(__name__)

PREFERRED_SECTIONS = (
    "projects",
    "experience",
)

MAX_INTERVIEW_RESULTS = 3


class InterviewResumeIndex:
    """Adapt hybrid retrieval to the existing ResumeIndex protocol.

    Prefer project and experience evidence.

    Fall back to other resume sections when insufficient
    project or experience results are available.
    """

    def __init__(
        self,
        resume_path: str | Path,
        *,
        enable_semantic: bool = True,
        embedder: Embedder | None = None,
    ):
        self.resume_path = Path(resume_path)

        chunks = load_resume_chunks(self.resume_path)

        self.index = HybridResumeIndex(
            chunks,
            enable_semantic=enable_semantic,
            embedder=embedder,
        )

        logger.info(
            "Interview resume index initialized: "
            "chunks=%d, semantic=%s, dimensions=%d",
            len(chunks),
            self.index.semantic_available,
            self.index.embedding_dimensions,
        )

    @property
    def semantic_available(self) -> bool:
        return self.index.semantic_available

    @property
    def chunk_count(self) -> int:
        return len(self.index.chunks)

    @property
    def embedding_dimensions(self) -> int:
        return self.index.embedding_dimensions

    def search(
        self,
        query: str,
        k: int = 3,
    ) -> list[dict]:
        """Return relevant resume evidence for the interviewer."""

        if not isinstance(query, str):
            return []

        if type(k) is not int or k <= 0:
            return []

        query = query.strip()

        if not query or len(query) > MAX_QUERY_CHARS:
            return []

        limit = min(k, MAX_INTERVIEW_RESULTS)

        # Prefer practical implementation evidence.
        preferred = self.index.search(
            query,
            k=limit,
            sections=PREFERRED_SECTIONS,
            prioritize_claims=True,
        )

        if len(preferred) >= limit:
            return preferred[:limit]

        # Search other sections when practical evidence
        # is unavailable or insufficient.
        additional = self.index.search(
            query,
            k=limit,
            prioritize_claims=True,
        )

        results = list(preferred)

        seen = {
            item["chunk_id"]
            for item in results
        }

        for item in additional:
            if item["chunk_id"] in seen:
                continue

            results.append(item)
            seen.add(item["chunk_id"])

            if len(results) >= limit:
                break

        return results[:limit]