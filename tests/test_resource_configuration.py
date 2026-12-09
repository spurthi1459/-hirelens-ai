"""Regression tests for worker resource configuration."""

from types import SimpleNamespace

import pytest

from agent.worker import worker_load
from ingest.embeddings import (
    DEFAULT_MODEL,
    FastEmbedEncoder,
)


def test_default_embedding_configuration():
    encoder = FastEmbedEncoder()

    assert encoder.model_name == DEFAULT_MODEL
    assert encoder.batch_size == 16
    assert encoder.threads == 2


def test_embedding_model_remains_lazy():
    encoder = FastEmbedEncoder()

    assert encoder._model is None


def test_custom_embedding_configuration():
    encoder = FastEmbedEncoder(
        batch_size=8,
        threads=1,
    )

    assert encoder.batch_size == 8
    assert encoder.threads == 1


def test_default_thread_selection_supported():
    encoder = FastEmbedEncoder(threads=None)

    assert encoder.threads is None


@pytest.mark.parametrize(
    "threads",
    [0, -1, True, 1.5, "2"],
)
def test_invalid_embedding_threads(threads):
    with pytest.raises(ValueError):
        FastEmbedEncoder(threads=threads)


@pytest.mark.parametrize(
    "batch_size",
    [0, -1, True, 1.5, "16"],
)
def test_invalid_embedding_batch_size(batch_size):
    with pytest.raises(ValueError):
        FastEmbedEncoder(batch_size=batch_size)


def test_idle_worker_reports_available_capacity():
    worker = SimpleNamespace(active_jobs=[])

    assert worker_load(worker) == 0.0


def test_busy_worker_reports_full_capacity():
    worker = SimpleNamespace(
        active_jobs=[object()]
    )

    assert worker_load(worker) == 1.0


def test_multiple_jobs_report_full_capacity():
    worker = SimpleNamespace(
        active_jobs=[object(), object()]
    )

    assert worker_load(worker) == 1.0