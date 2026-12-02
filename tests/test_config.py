import pytest

from shared.config import Settings


def test_defaults_when_env_is_empty():
    settings = Settings.from_env({})
    assert settings.transcriber == "stub"
    assert settings.analyzer == "stub"
    assert settings.rabbitmq_port == 5672
    assert settings.log_level == "INFO"


def test_reads_values_from_env():
    settings = Settings.from_env(
        {
            "RABBITMQ_HOST": "broker",
            "RABBITMQ_PORT": "5673",
            "TRANSCRIBER": "Deepgram",
            "ANALYZER": "llm",
            "LOG_LEVEL": "debug",
            "DATABASE_PATH": "/data/x.db",
        }
    )
    assert settings.rabbitmq_host == "broker"
    assert settings.rabbitmq_port == 5673
    assert settings.transcriber == "deepgram"
    assert settings.analyzer == "llm"
    assert settings.log_level == "DEBUG"
    assert settings.database_path == "/data/x.db"


def test_empty_values_fall_back_to_defaults():
    settings = Settings.from_env({"TRANSCRIBER": "", "RABBITMQ_PORT": "  "})
    assert settings.transcriber == "stub"
    assert settings.rabbitmq_port == 5672


@pytest.mark.parametrize(
    "env",
    [{"TRANSCRIBER": "whisper"}, {"ANALYZER": "magic"}, {"RABBITMQ_PORT": "abc"}, {"LOG_LEVEL": "LOUD"}],
)
def test_invalid_values_raise(env):
    with pytest.raises(ValueError):
        Settings.from_env(env)


def test_secrets_are_hidden_from_repr_and_describe():
    settings = Settings.from_env(
        {"DEEPGRAM_API_KEY": "dg-secret-123", "LLM_API_KEY": "llm-secret-456", "RABBITMQ_PASSWORD": "pw-789"}
    )
    text = repr(settings) + str(settings.describe())
    for secret in ("dg-secret-123", "llm-secret-456", "pw-789"):
        assert secret not in text
    assert settings.describe()["deepgram_api_key"] == "<set>"
    assert settings.describe()["s3_secret_key"] == "<empty>"


def test_secret_values_lists_only_non_empty_secrets():
    settings = Settings.from_env({"LLM_API_KEY": "llm-secret-456", "RABBITMQ_PASSWORD": "pw-789"})
    assert sorted(settings.secret_values()) == ["llm-secret-456", "pw-789"]
