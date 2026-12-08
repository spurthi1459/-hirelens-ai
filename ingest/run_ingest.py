"""Command-line resume ingestion pipeline."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from collections import Counter
from pathlib import Path

from ingest.chunk import (
    Chunk,
    chunk_resume,
    to_records,
)

from ingest.parse_resume import extract_text


DEFAULT_OUTPUT = Path(
    "data/resumes/generated/parsed.json"
)


def ingest_file(
    path: str | Path,
) -> list[Chunk]:

    text = extract_text(path)

    chunks = chunk_resume(text)

    if not chunks:

        raise ValueError(
            "No usable resume content found "
            "after preprocessing."
        )

    return chunks


def write_json(
    chunks: list[Chunk],
    output: str | Path,
) -> Path:

    output = Path(output)

    if output.suffix.lower() != ".json":

        raise ValueError(
            "Output file must use the .json extension."
        )

    output.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path = None

    try:

        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output.parent,
            suffix=".tmp",
            delete=False,
        ) as file:

            temporary_path = Path(file.name)

            json.dump(
                to_records(chunks),
                file,
                indent=2,
                ensure_ascii=False,
                allow_nan=False,
            )

        os.replace(
            temporary_path,
            output,
        )

    finally:

        if (
            temporary_path is not None
            and temporary_path.exists()
        ):

            temporary_path.unlink()

    return output


def build_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        description=(
            "Extract and preprocess a resume "
            "for HireLens AI."
        )
    )

    parser.add_argument(
        "resume",
        type=Path,
        help="Path to PDF, TXT or MD resume.",
    )

    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUTPUT,
        help="Output JSON path.",
    )

    return parser


def main(argv=None) -> int:

    parser = build_parser()

    args = parser.parse_args(argv)

    try:

        chunks = ingest_file(args.resume)

        output = write_json(
            chunks,
            args.out,
        )

    except (ValueError, OSError) as exc:

        print(
            f"Resume ingestion failed: {exc}",
            file=sys.stderr,
        )

        return 1

    sections = Counter(
        chunk.section
        for chunk in chunks
    )

    claim_count = sum(
        chunk.is_claim
        for chunk in chunks
    )

    print("\n===== HIRELENS RESUME INGESTION =====")

    print("Status: completed")

    print("Total chunks:", len(chunks))

    print("Claims detected:", claim_count)

    print(
        "Non-claim chunks:",
        len(chunks) - claim_count,
    )

    print("\nSections:")

    for section, count in sections.items():

        print(f"  {section}: {count}")

    print("\nOutput:", output.resolve())

    print("LLM API calls: 0")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())