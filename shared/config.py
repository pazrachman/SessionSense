"""Settings loaded from environment variables.

Secret fields are excluded from ``repr`` and from ``describe()`` so that a
Settings object can be logged safely.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields

VALID_TRANSCRIBERS = frozenset({"stub", "deepgram"})
VALID_ANALYZERS = frozenset({"stub", "llm"})
VALID_LOG_LEVELS = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})


def _secret(default: str = "") -> str:
    """Declare a field holding a secret: hidden from repr and logs."""
    return field(default=default, repr=False, metadata={"secret": True})


@dataclass(frozen=True)
class Settings:
    log_level: str = "INFO"

    rabbitmq_host: str = "localhost"
    rabbitmq_port: int = 5672
    rabbitmq_user: str = "guest"
    rabbitmq_password: str = _secret("guest")
    rabbitmq_vhost: str = "/"

    s3_endpoint_url: str = "http://localhost:8333"
    s3_access_key: str = _secret()
    s3_secret_key: str = _secret()
    s3_bucket: str = "sessionsense"

    database_path: str = "data/sessionsense.db"

    transcriber: str = "stub"
    deepgram_api_key: str = _secret()
    analyzer: str = "stub"
    llm_api_key: str = _secret()
    llm_model: str = ""

    worker_heartbeat_file: str = "/tmp/worker.heartbeat"

    def __post_init__(self) -> None:
        if self.transcriber not in VALID_TRANSCRIBERS:
            raise ValueError(
                f"TRANSCRIBER must be one of {sorted(VALID_TRANSCRIBERS)}, got {self.transcriber!r}"
            )
        if self.analyzer not in VALID_ANALYZERS:
            raise ValueError(
                f"ANALYZER must be one of {sorted(VALID_ANALYZERS)}, got {self.analyzer!r}"
            )
        if self.log_level not in VALID_LOG_LEVELS:
            raise ValueError(
                f"LOG_LEVEL must be one of {sorted(VALID_LOG_LEVELS)}, got {self.log_level!r}"
            )

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from environment variables (empty values fall back to defaults)."""
        env = os.environ if env is None else env
        defaults = cls()

        def get(name: str, default: str) -> str:
            value = env.get(name, "").strip()
            return value if value else default

        port_raw = get("RABBITMQ_PORT", str(defaults.rabbitmq_port))
        try:
            port = int(port_raw)
        except ValueError:
            raise ValueError(f"RABBITMQ_PORT must be an integer, got {port_raw!r}") from None

        return cls(
            log_level=get("LOG_LEVEL", defaults.log_level).upper(),
            rabbitmq_host=get("RABBITMQ_HOST", defaults.rabbitmq_host),
            rabbitmq_port=port,
            rabbitmq_user=get("RABBITMQ_USER", defaults.rabbitmq_user),
            rabbitmq_password=get("RABBITMQ_PASSWORD", defaults.rabbitmq_password),
            rabbitmq_vhost=get("RABBITMQ_VHOST", defaults.rabbitmq_vhost),
            s3_endpoint_url=get("S3_ENDPOINT_URL", defaults.s3_endpoint_url),
            s3_access_key=get("S3_ACCESS_KEY", defaults.s3_access_key),
            s3_secret_key=get("S3_SECRET_KEY", defaults.s3_secret_key),
            s3_bucket=get("S3_BUCKET", defaults.s3_bucket),
            database_path=get("DATABASE_PATH", defaults.database_path),
            transcriber=get("TRANSCRIBER", defaults.transcriber).lower(),
            deepgram_api_key=get("DEEPGRAM_API_KEY", defaults.deepgram_api_key),
            analyzer=get("ANALYZER", defaults.analyzer).lower(),
            llm_api_key=get("LLM_API_KEY", defaults.llm_api_key),
            llm_model=get("LLM_MODEL", defaults.llm_model),
            worker_heartbeat_file=get("WORKER_HEARTBEAT_FILE", defaults.worker_heartbeat_file),
        )

    def secret_values(self) -> list[str]:
        """Return the non-empty secret values, e.g. for log redaction."""
        return [
            getattr(self, f.name)
            for f in fields(self)
            if f.metadata.get("secret") and getattr(self, f.name)
        ]

    def describe(self) -> dict[str, object]:
        """A log-safe view: secrets are replaced by '<set>' or '<empty>'."""
        result: dict[str, object] = {}
        for f in fields(self):
            value = getattr(self, f.name)
            if f.metadata.get("secret"):
                result[f.name] = "<set>" if value else "<empty>"
            else:
                result[f.name] = value
        return result
