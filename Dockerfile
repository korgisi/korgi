# Multi-stage production image for the Korgi server (FastAPI + Pydantic AI).
# Build: docker build -t korgi-server .

# ---------- Build stage ----------
FROM python:3.12-slim-bookworm AS builder

COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /uvx /bin/

# UV_COMPILE_BYTECODE: precompile .pyc on install for faster startup
# UV_LINK_MODE=copy:   avoid hardlink warnings when /root/.cache is a tmpfs
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never

WORKDIR /app

# Install dependencies first (cached layer) — copy only the lock + manifest.
COPY pyproject.toml uv.lock .python-version ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev

# Copy source and install the project itself into the venv.
COPY . .
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev

# ---------- Runner stage ----------
FROM python:3.12-slim-bookworm AS runner

ARG KORGI_VERSION=""

LABEL org.opencontainers.image.title="Korgi Server" \
      org.opencontainers.image.description="Self-hosted single-user AI agent backend for Korgi" \
      org.opencontainers.image.source="https://github.com/korgisi/korgi" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.version="${KORGI_VERSION}"

RUN apt-get update && \
    apt-get install -y --no-install-recommends ca-certificates && \
    rm -rf /var/lib/apt/lists/*

RUN groupadd --system --gid 1001 app && \
    useradd --system --uid 1001 --gid app appuser

WORKDIR /app

# Copy the fully-resolved venv + the application source from the builder.
COPY --from=builder --chown=appuser:app /app /app

# Put the venv on PATH so `python` resolves to it without `uv run`.
ENV PATH="/app/.venv/bin:${PATH}" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT="8080" \
    KORGI_VERSION="${KORGI_VERSION}"

USER appuser

# One process: the HTTP API (PORT, default 8080), agent runs and background tasks.
# Run a single instance.
EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD ["python", "-c", "import os, sys, urllib.request; port = os.environ.get('PORT', '8080'); sys.exit(0 if urllib.request.urlopen(f'http://127.0.0.1:{port}/healthz', timeout=3).status == 200 else 1)"]

CMD ["python", "-m", "src.main"]
