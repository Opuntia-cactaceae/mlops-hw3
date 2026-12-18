FROM ghcr.io/astral-sh/uv:0.8.22-python3.12-bookworm-slim

ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy PYTHONUNBUFFERED=1
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project
ENV PATH="/app/.venv/bin:$PATH"
COPY app ./app
COPY services ./services
COPY migrations ./migrations
COPY tools ./tools
COPY configs ./configs
COPY prompts ./prompts
COPY alembic.ini ./
COPY data ./data
COPY experiments ./experiments
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-graceful-shutdown", "95"]
