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
COPY services/transcription_worker/requirements.txt services/transcription_worker/requirements.txt
RUN pip install -r services/transcription_worker/requirements.txt

COPY shared/ shared/
COPY services/transcription_worker/transcription_worker/ transcription_worker/

USER app

CMD ["python", "-m", "transcription_worker.main"]
