# SessionSense

**An AI pipeline that turns a therapy-session recording into findings a reviewer can trust: every claim the LLM makes must cite the transcript, or it is rejected.**

Course project, *Advanced Systems Development Using AI* (Reichman University, 2026). The sessions are public role-play demonstrations from YouTube, not real patients.

## Highlights

- **Distributed pipeline:** a FastAPI API and three Python workers connected by RabbitMQ queues, with S3-compatible object storage (SeaweedFS) and SQLite. One `docker compose up` starts everything, with health checks.
- **Media, transcript, analysis:** FFmpeg cuts the excerpt, Deepgram transcribes it, and an LLM (via OpenRouter) extracts findings and follow-up questions.
- **Validation of LLM output:** a pure citation check keeps a finding only if every turn it cites exists in the session and is a client turn. Anything else is rejected and stored with the reasons.
- **Testing:** a pytest suite with stubs for Deepgram and the LLM (`TRANSCRIBER=stub`, `ANALYZER=stub`), so it runs with no network and no API cost. An end-to-end rehearsal script (`samples/rehearsal_check.sh`) runs 12 checks against the running stack: caching, topic search, emotion timeline, signed clip links, per-user isolation and persistence after a restart.
- **Observability:** OpenTelemetry traces follow each job across the API and every worker (trace context travels in RabbitMQ headers) and are exported to New Relic, with the queue wait of each stage.
- **Performance:** the analysis path was profiled with cProfile and cut from 131k to 71k function calls, with the same output.
- **Security:** bearer-token users, per-user isolation (another user's job returns 404), clip links that expire, and no secrets or transcript text in logs or spans.

## Architecture

```mermaid
flowchart LR
    C[Client] -->|POST /sessions| API[API<br/>FastAPI + SQLite]
    API -->|media.jobs| MW[Media worker<br/>FFmpeg]
    MW -->|excerpt clip| S3[(SeaweedFS<br/>S3 storage)]
    MW -->|transcription.jobs| TW[Transcription worker<br/>Deepgram + cache]
    C -->|POST /jobs/id/roles| API
    API -->|analysis.jobs| AW[Analysis worker<br/>LLM + citation check]
    MW & TW & AW -->|job.events| API
    C -->|result, topic search,<br/>emotion timeline, clip link| API
```

| Endpoint | What it does |
|---|---|
| `POST /sessions` | Submit a session (transcript or media) and get a job ID at once |
| `POST /jobs/{job_id}/media` | Upload the audio or video file for a media job |
| `POST /jobs/{job_id}/roles` | Confirm which speaker is the therapist and which is the client |
| `GET /jobs/{job_id}`, `/transcript`, `/result` | Job status, transcript and checked analysis |
| `GET /topics/search`, `/jobs/{job_id}/emotion-timeline`, `/jobs/{job_id}/clip-link` | See below |

Interactive API docs: http://localhost:8000/docs

## Run

```bash
cp .env.example .env   # keys are optional: with empty values the stubs are used
docker compose up --build -d
docker compose ps      # all services should be "healthy"
```

| What | URL |
|---|---|
| API health | http://localhost:8000/health |
| RabbitMQ management UI | http://localhost:15672 (sessionsense / sessionsense-dev) |
| SeaweedFS S3 API | http://localhost:8333 |

## Layout

- `services/api`: FastAPI app, SQLite on the `api-sqlite` volume
- `services/media_worker`: cuts the excerpt with FFmpeg and stores it
- `services/transcription_worker`: transcribes with Deepgram, with a cache
- `services/analysis_worker`: LLM analysis and the citation check
- `shared/`: config from the environment, logging (with secret masking), RabbitMQ helpers (retrying connect, durable queues), tracing, storage, and the `Transcriber` and `Analyzer` interfaces with their stubs
- `samples/`: the session excerpts used in the demo and `rehearsal_check.sh`
- `scripts/profile_analysis.py`: the cProfile run on saved fictional input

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
