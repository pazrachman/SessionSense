import logging

from shared.logging_setup import REDACTED, RedactingFormatter, setup_logging


def _record(msg, *args, exc_info=None):
    return logging.LogRecord("test", logging.INFO, __file__, 1, msg, args, exc_info)


def test_formatter_masks_secrets_in_message_and_args():
    formatter = RedactingFormatter("%(message)s", secrets=["sk-very-secret"])
    output = formatter.format(_record("key=%s", "sk-very-secret"))
    assert "sk-very-secret" not in output
    assert REDACTED in output


def test_formatter_masks_secrets_in_tracebacks():
    formatter = RedactingFormatter("%(message)s", secrets=["sk-very-secret"])
    try:
        raise RuntimeError("bad key sk-very-secret")
    except RuntimeError:
        import sys

        output = formatter.format(_record("failed", exc_info=sys.exc_info()))
    assert "sk-very-secret" not in output


def test_formatter_ignores_empty_and_too_short_secrets():
    formatter = RedactingFormatter("%(message)s", secrets=["", "ab"])
    assert formatter.format(_record("ab cd")) == "ab cd"


def test_setup_logging_configures_root_logger(capsys):
    setup_logging("unit-test", "DEBUG", secrets=["top-secret-value"])
    logging.getLogger("demo").debug("hello top-secret-value")
    out = capsys.readouterr().out
    assert "[unit-test]" in out
    assert "hello ***" in out
    assert logging.getLogger().level == logging.DEBUG
    assert logging.getLogger("pika").level == logging.WARNING
