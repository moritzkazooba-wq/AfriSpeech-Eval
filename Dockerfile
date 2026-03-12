# Stage 1: Base with system dependencies
FROM nvidia/cuda:12.4.1-runtime-ubuntu22.04 AS base
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg libavcodec-extra \
    libopencore-amrnb0 libopencore-amrwb0 libgsm1 \
    python3.12 python3.12-dev python3.12-venv \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv
ENV UV_PYTHON=python3.12

# Stage 2: Dependencies (cached layer)
FROM base AS deps
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-install-project --no-dev \
    --extra ml-core --extra ml-extras --extra api

# Stage 3: Application
FROM deps AS app
COPY . .
RUN uv sync --frozen --no-dev --no-editable \
    --extra ml-core --extra ml-extras --extra api
ENV PATH="/app/.venv/bin:$PATH"
EXPOSE 8000
CMD ["uvicorn", "afrispeech_eval.api.app:app", "--host", "0.0.0.0"]
