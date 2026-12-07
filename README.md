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

## Topic search and clip links

- `GET /topics/search?topic=work`: kept findings from the caller's finished sessions whose topic contains the search words as whole words, case-insensitive ("work" matches "work" and "work stress", not "homework"). Each result has the session title, job_id, topic, feeling ("unclear" when it cannot be told), explanation, and evidence quoted from the stored turns with YouTube links. Results are ordered oldest session first, then by time. Follow-up questions that cite the same turns as those findings are returned too.
- `GET /jobs/{job_id}/clip-link[?turn_id=t3]`: a presigned URL to the stored excerpt clip, valid for `CLIP_LINK_TTL_SECONDS` (default 600). With `turn_id`, `#t=<start>,<end>` is appended so the browser plays exactly that turn. Transcript-only sessions have no clip: you get a 404 that points to the YouTube link. A media job that hasn't been processed yet gets a 409. The URL is never logged.
- `GET /jobs/{job_id}/emotion-timeline`: the client's feelings over one finished session, built only from stored kept findings and turns (no model calls). It returns `points` (one per finding, in time order, with quote and YouTube link), `shifts` (where the feeling changes; "unclear" is skipped when comparing) and a `summary` such as "Started with frustration, ended with relief (2 shifts)." You get a 404 for someone else's job and a 409 until the analysis has finished.

Analysis prompt v2 asks for broad topic labels (work, relationships, family, self-worth, health, anger, coping, daily life) and puts the detail in the explanation, so topic search groups related findings. Bumping `PROMPT_VERSION` changes the analysis cache key, so results from v1 are not reused.

## Tracing

The API and the three workers send OpenTelemetry spans by OTLP/HTTP to New Relic (`OTLP_ENDPOINT`, default `https://otlp.nr-data.net:4318`) with the `api-key` header from `NEW_RELIC_LICENSE_KEY`. If the key is empty, nothing is exported.

- Trace context (W3C `traceparent`) travels in RabbitMQ message headers, so each worker continues the trace of the request or worker that queued the job. Results flow back the same way through `job.events`.
- Each job stores its submit span's trace context. `POST /jobs/{job_id}/roles` and media upload start a new trace that links to it.
- Every span has `job_id` and `stage`. Consumer spans also record `job.queued_at`, `worker.started_at` and `job.queue_wait_seconds`. For analysis, `job.queued_at` is the job's `analysis_queued_at`.
- Spans never contain transcript text, object keys, tokens, clip URLs or exception messages (only `error.type`).

## Tests

```bash
python3.12 -m venv .venv
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest
```
