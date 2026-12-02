# SessionSense

Backend for reviewing therapy sessions. This is the skeleton: every service starts and is healthy, with no business logic yet.

## Run

```bash
cp .env.example .env   # optional; empty values use the defaults
docker compose up --build -d
docker compose ps      # all services should be "healthy"
```

| What | URL |
|---|---|
| API health | http://localhost:8000/health |
| RabbitMQ management UI | http://localhost:15672 (sessionsense / sessionsense-dev) |
| SeaweedFS S3 API | http://localhost:8333 |

## Layout

- `services/api`: FastAPI app (`GET /health`), SQLite on the `api-sqlite` volume
- `services/media_worker`, `services/transcription_worker`, `services/analysis_worker`: consume `media.jobs`, `transcription.jobs`, `analysis.jobs`. For now each one logs the message and acks it.
- `shared/`: config from the environment, logging (with secret masking), RabbitMQ helpers (retrying connect, durable queues), worker heartbeat, and the `Transcriber` and `Analyzer` interfaces with their stubs

`TRANSCRIBER=stub|deepgram` and `ANALYZER=stub|llm` select the implementation. Both default to `stub`.

## Tests

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
```
