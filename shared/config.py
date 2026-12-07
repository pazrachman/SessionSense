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

DEFAULT_MAX_UPLOAD_BYTES = 500 * 1024 * 1024  # 500 MiB: a full session video
DEFAULT_CLIP_LINK_TTL_SECONDS = 600  # presigned clip links expire after 10 minutes
MAX_PRESIGN_SECONDS = 7 * 24 * 3600  # SigV4 limit
DEFAULT_OTLP_ENDPOINT = "https://otlp.nr-data.net:4318"  # New Relic OTLP/HTTP (US)

UserTokens = tuple[tuple[str, str], ...]


def parse_user_tokens(raw: str) -> UserTokens:
    """Parse USER_TOKENS="alice:<token>,bob:<token>" into (user, token) pairs.

    Error messages name users only, never tokens.
    """
    pairs: list[tuple[str, str]] = []
    users: set[str] = set()
    tokens: set[str] = set()
    for position, entry in enumerate(raw.split(","), start=1):
        entry = entry.strip()
        if not entry:
            continue
        user, sep, token = entry.partition(":")
        user, token = user.strip(), token.strip()
        if not sep or not user or not token:
            raise ValueError(f"USER_TOKENS entry {position} must look like 'user:token'")
        if user in users:
            raise ValueError(f"USER_TOKENS lists user {user!r} more than once")
        if token in tokens:
            raise ValueError(f"USER_TOKENS gives user {user!r} a token that is already in use")
        users.add(user)
        tokens.add(token)
        pairs.append((user, token))
    return tuple(pairs)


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
    # Host used to sign presigned URLs; must be reachable by whoever opens them.
    s3_public_endpoint_url: str = "http://localhost:8333"
    s3_region: str = "us-east-1"
    s3_access_key: str = _secret()
    s3_secret_key: str = _secret()
    s3_bucket: str = "sessionsense"

    database_path: str = "data/sessionsense.db"

    transcriber: str = "stub"
    deepgram_api_key: str = _secret()
    analyzer: str = "stub"
    llm_api_key: str = _secret()
    llm_model: str = "google/gemini-2.5-flash-lite"
    llm_max_tokens: int = 2000

    worker_heartbeat_file: str = "/tmp/worker.heartbeat"

    # Tracing: spans are exported only when the license key is set.
    otlp_endpoint: str = DEFAULT_OTLP_ENDPOINT
    new_relic_license_key: str = _secret()

    # API only
    user_tokens: UserTokens = field(default=(), repr=False, metadata={"secret": True})
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES
    clip_link_ttl_seconds: int = DEFAULT_CLIP_LINK_TTL_SECONDS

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
        if self.llm_max_tokens <= 0:
            raise ValueError("LLM_MAX_TOKENS must be a positive integer")
        if self.max_upload_bytes <= 0:
            raise ValueError("MAX_UPLOAD_BYTES must be a positive integer")
        if not 1 <= self.clip_link_ttl_seconds <= MAX_PRESIGN_SECONDS:
            raise ValueError(f"CLIP_LINK_TTL_SECONDS must be between 1 and {MAX_PRESIGN_SECONDS}")

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> Settings:
        """Build settings from environment variables (empty values fall back to defaults)."""
        env = os.environ if env is None else env
        defaults = cls()

        def get(name: str, default: str) -> str:
            value = env.get(name, "").strip()
            return value if value else default

        def get_int(name: str, default: int) -> int:
            raw = get(name, str(default))
            try:
                return int(raw)
            except ValueError:
                raise ValueError(f"{name} must be an integer, got {raw!r}") from None

        return cls(
            log_level=get("LOG_LEVEL", defaults.log_level).upper(),
            rabbitmq_host=get("RABBITMQ_HOST", defaults.rabbitmq_host),
            rabbitmq_port=get_int("RABBITMQ_PORT", defaults.rabbitmq_port),
            rabbitmq_user=get("RABBITMQ_USER", defaults.rabbitmq_user),
            rabbitmq_password=get("RABBITMQ_PASSWORD", defaults.rabbitmq_password),
            rabbitmq_vhost=get("RABBITMQ_VHOST", defaults.rabbitmq_vhost),
            s3_endpoint_url=get("S3_ENDPOINT_URL", defaults.s3_endpoint_url),
            s3_public_endpoint_url=get("S3_PUBLIC_ENDPOINT_URL", defaults.s3_public_endpoint_url),
            s3_region=get("S3_REGION", defaults.s3_region),
            s3_access_key=get("S3_ACCESS_KEY", defaults.s3_access_key),
            s3_secret_key=get("S3_SECRET_KEY", defaults.s3_secret_key),
            s3_bucket=get("S3_BUCKET", defaults.s3_bucket),
            database_path=get("DATABASE_PATH", defaults.database_path),
            transcriber=get("TRANSCRIBER", defaults.transcriber).lower(),
            deepgram_api_key=get("DEEPGRAM_API_KEY", defaults.deepgram_api_key),
            analyzer=get("ANALYZER", defaults.analyzer).lower(),
            llm_api_key=get("LLM_API_KEY", defaults.llm_api_key),
            llm_model=get("LLM_MODEL", defaults.llm_model),
            llm_max_tokens=get_int("LLM_MAX_TOKENS", defaults.llm_max_tokens),
            worker_heartbeat_file=get("WORKER_HEARTBEAT_FILE", defaults.worker_heartbeat_file),
            otlp_endpoint=get("OTLP_ENDPOINT", defaults.otlp_endpoint),
            new_relic_license_key=get("NEW_RELIC_LICENSE_KEY", defaults.new_relic_license_key),
            user_tokens=parse_user_tokens(env.get("USER_TOKENS", "")),
            max_upload_bytes=get_int("MAX_UPLOAD_BYTES", defaults.max_upload_bytes),
            clip_link_ttl_seconds=get_int("CLIP_LINK_TTL_SECONDS", defaults.clip_link_ttl_seconds),
        )

    def secret_values(self) -> list[str]:
        """Return the non-empty secret values, e.g. for log redaction.

        Each user token is returned on its own so it is masked wherever it appears.
        """
        values: list[str] = []
        for f in fields(self):
            if not f.metadata.get("secret"):
                continue
            value = getattr(self, f.name)
            if f.name == "user_tokens":
                values.extend(token for _user, token in value)
            elif value:
                values.append(value)
        return values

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
