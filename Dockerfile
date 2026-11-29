# One image for the three Python services (api, worker, ingest): only the command changes.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1
WORKDIR /srv

# Dependencies first: this layer is cached while only the code changes
COPY requirements.txt .
RUN pip install -r requirements.txt

# Do not run as root. --chown: the code is readable whatever the permissions of the files on the host
RUN useradd --create-home --uid 1000 appuser && mkdir -p /srv/results && chown appuser /srv/results
COPY --chown=appuser:appuser app ./app
COPY --chown=appuser:appuser knowledge ./knowledge
COPY --chown=appuser:appuser scripts ./scripts
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health', timeout=4)" || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
