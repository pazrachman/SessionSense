"""Names of the RabbitMQ queues used by the processing pipeline."""

MEDIA_JOBS = "media.jobs"
TRANSCRIPTION_JOBS = "transcription.jobs"
ANALYSIS_JOBS = "analysis.jobs"

ALL_QUEUES = (MEDIA_JOBS, TRANSCRIPTION_JOBS, ANALYSIS_JOBS)
