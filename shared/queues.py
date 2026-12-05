"""Names of the RabbitMQ queues used by the processing pipeline."""

MEDIA_JOBS = "media.jobs"
TRANSCRIPTION_JOBS = "transcription.jobs"
ANALYSIS_JOBS = "analysis.jobs"

# Workers publish progress here ({job_id, stage, status, reason}); the API consumes it.
JOB_EVENTS = "job.events"

ALL_QUEUES = (MEDIA_JOBS, TRANSCRIPTION_JOBS, ANALYSIS_JOBS, JOB_EVENTS)
