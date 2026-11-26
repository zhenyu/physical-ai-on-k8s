# pai-runtime: Temporal worker, stage-in/stage-out helper and the CPU task programs.
# GPU workloads use their own NVIDIA images; this image only wraps them.
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install ".[data]" && useradd --uid 10001 --create-home pai

USER 10001
CMD ["pai-worker"]
