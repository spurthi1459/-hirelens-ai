"""Command-line testing for resume retrieval."""

from __future__ import annotations

import argparse
import sys
import time

from pathlib import Path

from ingest.embeddings import (
    DEFAULT_MODEL,
    FastEmbedEncoder,
)

from ingest.retrieval import (
    DEFAULT_MIN_SIMILARITY,
    HybridResumeIndex,
    load_resume_chunks,
)


DEFAULT_RESUME = Path(
    "data/resumes/generated/parsed.json"
)


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Search an ingested HireLens resume."
        )
    )

    parser.add_argument(
        "query",
        help="Resume search query.",
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=DEFAULT_RESUME,
    )

    parser.add_argument(
        "--mode",
        choices=[
            "hybrid",
            "keyword",
            "semantic",
        ],
        default="hybrid",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
    )

    parser.add_argument(
        "--section",
        action="append",
        default=None,
    )

    parser.add_argument(
        "--claims",
        action="store_true",
        help="Prioritize relevant technical claims.",
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--min-similarity",
        type=float,
        default=DEFAULT_MIN_SIMILARITY,
    )

    parser.add_argument(
        "--compare",
        action="store_true",
        help="Compare keyword, semantic and hybrid results.",
    )

    return parser


def print_results(
    results: list[dict],
    mode: str,
    elapsed_ms: float,
) -> None:

    print(
        f"\n===== {mode.upper()} SEARCH ====="
    )

    print(
        f"Results: {len(results)}"
    )

    print(
        f"Search latency: {elapsed_ms:.2f} ms"
    )

    if not results:

        print(
            "No relevant resume chunks found."
        )

        return

    for rank, result in enumerate(
        results,
        start=1,
    ):

        scores = result.get(
            "scores",
            {},
        )

        print(
            f"\n[{rank}] {result['chunk_id']}"
        )

        print(
            f"Section: {result['section']}"
        )

        print(
            f"Claim: {result['is_claim']}"
        )

        print(
            f"Ranking score: "
            f"{scores.get('ranking')}"
        )

        print(
            f"Keyword score: "
            f"{scores.get('keyword')}"
        )

        print(
            f"Semantic similarity: "
            f"{scores.get('semantic')}"
        )

        print(
            f"Text: {result['text']}"
        )


def main(
    argv: list[str] | None = None,
) -> int:

    parser = build_parser()

    args = parser.parse_args(argv)

    if args.top_k < 1:

        parser.error(
            "--top-k must be positive."
        )

    try:

        chunks = load_resume_chunks(
            args.resume
        )

        enable_semantic = (
            args.compare
            or args.mode != "keyword"
        )

        encoder = (
            FastEmbedEncoder(
                model_name=args.model
            )
            if enable_semantic
            else None
        )

        started = time.perf_counter()

        index = HybridResumeIndex(
            chunks,
            embedder=encoder,
            enable_semantic=enable_semantic,
            min_similarity=args.min_similarity,
        )

        initialization_ms = (
            time.perf_counter() - started
        ) * 1000

        print(
            "\n===== HIRELENS RESUME RETRIEVAL ====="
        )

        print(
            f"Resume chunks: {len(chunks)}"
        )

        print(
            f"Semantic available: "
            f"{index.semantic_available}"
        )

        print(
            f"Embedding dimensions: "
            f"{index.embedding_dimensions}"
        )

        print(
            f"Index initialization: "
            f"{initialization_ms:.2f} ms"
        )

        print(
            f"Query: {args.query}"
        )

        print(
            f"Claim prioritization: {args.claims}"
        )

        print(
            "Paid embedding API calls: 0"
        )

        if index.semantic_error:

            print(
                f"Semantic warning: "
                f"{index.semantic_error}"
            )

        modes = (
            ["keyword", "semantic", "hybrid"]
            if args.compare
            else [args.mode]
        )

        for mode in modes:

            started = time.perf_counter()

            results = index.search(
                args.query,
                k=args.top_k,
                mode=mode,
                sections=args.section,
                prioritize_claims=args.claims,
                include_scores=True,
            )

            elapsed_ms = (
                time.perf_counter() - started
            ) * 1000

            print_results(
                results,
                mode,
                elapsed_ms,
            )

            if index.semantic_error:

                print(
                    "Semantic retrieval warning: "
                    f"{index.semantic_error}"
                )

        return 0

    except (
        ValueError,
        TypeError,
        OSError,
    ) as exc:

        print(
            f"Resume search failed: {exc}",
            file=sys.stderr,
        )

        return 1


if __name__ == "__main__":

    raise SystemExit(main())