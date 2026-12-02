# Build context: repository root (see compose.yaml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --no-create-home --shell /usr/sbin/nologin app

WORKDIR /app

COPY shared/requirements.txt shared/requirements.txt
COPY services/analysis_worker/requirements.txt services/analysis_worker/requirements.txt
RUN pip install -r services/analysis_worker/requirements.txt

COPY shared/ shared/
COPY services/analysis_worker/analysis_worker/ analysis_worker/

USER app

CMD ["python", "-m", "analysis_worker.main"]
