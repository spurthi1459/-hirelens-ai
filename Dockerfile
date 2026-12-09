FROM python:3.11-slim

COPY --from=ghcr.io/astral-sh/uv:0.12.3 /uv /uvx /bin/

WORKDIR /app

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PATH="/app/.venv/bin:$PATH" \
    APP_ENV=production \
    FASTEMBED_CACHE_PATH=/app/models/fastembed \
    HF_HOME=/app/models/huggingface \
    XDG_CACHE_HOME=/app/models/cache

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml uv.lock ./

RUN uv sync --locked --no-dev --no-install-project

COPY . .

RUN uv sync --locked --no-dev

RUN groupadd --system appuser \
    && useradd --system --gid appuser --create-home appuser \
    && mkdir -p /app/models/fastembed \
        /app/models/huggingface \
        /app/models/cache \
        /app/data/transcripts \
    && chown -R appuser:appuser /app/models /app/data

USER appuser

RUN python agent/worker.py download-files

RUN python -c "from ingest.embeddings import FastEmbedEncoder; encoder = FastEmbedEncoder(); vector = encoder.embed_query('Python programming'); assert vector.shape == (384,); print('Embedding model ready:', vector.shape)"

EXPOSE 8081

CMD ["python", "agent/worker.py", "start"]
