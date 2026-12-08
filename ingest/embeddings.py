"""Local embedding generation for resume retrieval."""

from __future__ import annotations

from typing import Protocol, Sequence

import numpy as np


DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"

DEFAULT_DIMENSIONS = 384


class EmbeddingError(RuntimeError):
    """Raised when embedding generation fails."""


class Embedder(Protocol):
    """Interface for real and test embedding providers."""

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:
        ...

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:
        ...


def normalize_vectors(
    vectors: np.ndarray,
) -> np.ndarray:
    """Normalize vectors for cosine similarity."""

    array = np.asarray(
        vectors,
        dtype=np.float32,
    )

    if array.ndim not in (1, 2):
        raise ValueError(
            "Embeddings must be one or two dimensional."
        )

    if array.shape[-1] == 0:
        raise ValueError(
            "Embedding dimensions cannot be empty."
        )

    if not np.all(np.isfinite(array)):
        raise ValueError(
            "Embeddings contain non-finite values."
        )

    norms = np.linalg.norm(
        array,
        axis=-1,
        keepdims=True,
    )

    if not np.all(np.isfinite(norms)):
        raise ValueError(
            "Embedding norms contain non-finite values."
        )

    if np.any(norms <= 1e-12):
        raise ValueError(
            "Zero-length embeddings are not supported."
        )

    return array / norms


class FastEmbedEncoder:
    """Generate embeddings using a local FastEmbed model."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        *,
        batch_size: int = 32,
        cache_dir: str | None = None,
    ):

        if not isinstance(model_name, str):
            raise TypeError(
                "Model name must be a string."
            )

        if not model_name.strip():
            raise ValueError(
                "Model name cannot be empty."
            )

        if type(batch_size) is not int or batch_size < 1:
            raise ValueError(
                "Batch size must be a positive integer."
            )

        self.model_name = model_name

        self.batch_size = batch_size

        self.cache_dir = cache_dir

        self._model = None

    def _load_model(self):

        if self._model is not None:
            return self._model

        try:

            from fastembed import TextEmbedding

            kwargs = {
                "model_name": self.model_name,
            }

            if self.cache_dir is not None:
                kwargs["cache_dir"] = self.cache_dir

            self._model = TextEmbedding(
                **kwargs
            )

        except Exception as exc:

            raise EmbeddingError(
                "Unable to initialize the local embedding model."
            ) from exc

        return self._model

    def embed_documents(
        self,
        texts: Sequence[str],
    ) -> np.ndarray:

        if isinstance(texts, str):
            raise TypeError(
                "Expected a sequence of document strings."
            )

        documents = list(texts)

        if not documents:
            return np.empty(
                (0, 0),
                dtype=np.float32,
            )

        if any(
            not isinstance(text, str)
            or not text.strip()
            for text in documents
        ):

            raise ValueError(
                "Documents must contain non-empty text."
            )

        model = self._load_model()

        try:

            vectors = list(
                model.passage_embed(
                    documents,
                    batch_size=self.batch_size,
                )
            )

            array = np.asarray(
                vectors,
                dtype=np.float32,
            )

            if (
                array.ndim != 2
                or array.shape[0] != len(documents)
            ):

                raise ValueError(
                    "Unexpected document embedding shape."
                )

            return normalize_vectors(array)

        except Exception as exc:

            raise EmbeddingError(
                "Document embedding generation failed."
            ) from exc

    def embed_query(
        self,
        query: str,
    ) -> np.ndarray:

        if not isinstance(query, str):
            raise TypeError(
                "Query must be a string."
            )

        query = query.strip()

        if not query:
            raise ValueError(
                "Query cannot be empty."
            )

        model = self._load_model()

        try:

            vectors = list(
                model.query_embed(query)
            )

            if len(vectors) != 1:

                raise ValueError(
                    "Expected exactly one query embedding."
                )

            vector = np.asarray(
                vectors[0],
                dtype=np.float32,
            )

            if vector.ndim != 1:

                raise ValueError(
                    "Unexpected query embedding shape."
                )

            return normalize_vectors(vector)

        except Exception as exc:

            raise EmbeddingError(
                "Query embedding generation failed."
            ) from exc