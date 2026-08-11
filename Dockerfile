FROM python:3.12.13-slim AS builder

ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1
WORKDIR /build
COPY requirements.lock pyproject.toml README.md ./
COPY src ./src
RUN python -m pip install --prefix=/install -r requirements.lock && \
    python -m pip install --prefix=/install --no-deps .

FROM python:3.12.13-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    SENTINEL_ROOT=/app \
    SENTINEL_RUNTIME=/runtime \
    SENTINEL_ENV=production
WORKDIR /app
RUN groupadd --gid 10001 sentinel && useradd --uid 10001 --gid sentinel --no-create-home sentinel
COPY --from=builder /install /usr/local
COPY --chown=sentinel:sentinel configs ./configs
COPY --chown=sentinel:sentinel scripts ./scripts
RUN mkdir /runtime && chown sentinel:sentinel /runtime
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/ready', timeout=2)"
CMD ["sentinel-api"]
