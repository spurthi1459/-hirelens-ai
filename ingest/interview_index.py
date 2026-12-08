
"""Resume retrieval adapter for the interview agent."""

from __future__ import annotations

import logging
from pathlib import Path

from ingest.embeddings import Embedder
from ingest.retrieval import (
    HybridResumeIndex,
    MAX_QUERY_CHARS,
    MAX_INDEX_CHUNKS,
    ResumeChunk,
    load_resume_chunks,
)


logger = logging.getLogger(__name__)

PREFERRED_SECTIONS = (
    "projects",
    "experience",
)

MAX_INTERVIEW_RESULTS = 3


def validate_resume_records(
    records: list[dict],
) -> list[ResumeChunk]:
    """Validate resume chunks loaded from a database."""

    if not isinstance(records, list):
        raise ValueError(
            "Resume records must contain a list of chunks."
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
            for value in (
                chunk_id,
                section,
                text,
            )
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


class InterviewResumeIndex:
    """Adapt hybrid retrieval to the ResumeIndex protocol.

    Supports both local JSON files and database records.
    """

    def __init__(
        self,
        resume_path: str | Path,
        *,
        enable_semantic: bool = True,
        embedder: Embedder | None = None,
    ):

        self.resume_path: Path | None = Path(
            resume_path
        )

        chunks = load_resume_chunks(
            self.resume_path
        )

        self._initialize(
            chunks,
            enable_semantic=enable_semantic,
            embedder=embedder,
        )

    @classmethod
    def from_records(
        cls,
        records: list[dict],
        *,
        enable_semantic: bool = True,
        embedder: Embedder | None = None,
    ) -> InterviewResumeIndex:
        """Create an index without a temporary JSON file."""

        chunks = validate_resume_records(records)

        instance = cls.__new__(cls)

        instance.resume_path = None

        instance._initialize(
            chunks,
            enable_semantic=enable_semantic,
            embedder=embedder,
        )

        return instance

    def _initialize(
        self,
        chunks: list[ResumeChunk],
        *,
        enable_semantic: bool,
        embedder: Embedder | None,
    ):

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
        """Return relevant resume evidence."""

        if not isinstance(query, str):
            return []

        if type(k) is not int or k <= 0:
            return []

        query = query.strip()

        if not query or len(query) > MAX_QUERY_CHARS:
            return []

        limit = min(
            k,
            MAX_INTERVIEW_RESULTS,
        )

        preferred = self.index.search(
            query,
            k=limit,
            sections=PREFERRED_SECTIONS,
            prioritize_claims=True,
        )

        if len(preferred) >= limit:
            return preferred[:limit]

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
