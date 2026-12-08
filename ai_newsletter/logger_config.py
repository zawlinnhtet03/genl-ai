# File: ai_newsletter/logger_config.py

import logging
import os
from logging.handlers import RotatingFileHandler
from pathlib import Path

# Log next to the repo (not the CWD) so every entrypoint shares one log file.
LOG_FILE = Path(
    os.getenv("NEWSLETTER_LOG_FILE", Path(__file__).resolve().parent.parent / "logs" / "ai_newsletter_runtime.log")
)
LOG_MAX_BYTES = 5 * 1024 * 1024  # 5 MB
LOG_BACKUP_COUNT = 3

# Third-party loggers that flood the log at DEBUG (litellm logs every HTTP call).
NOISY_LOGGERS = ("LiteLLM", "litellm", "httpx", "httpcore", "urllib3", "watchfiles", "asyncio")

_CONSOLE_MARKER = "_newsletter_console"


def setup_file_logging(log_level: int = logging.INFO, console_level: int = logging.WARNING) -> None:
    """Attach a rotating file handler (and a console handler) to the root logger."""

    root = logging.getLogger()
    if any(isinstance(h, RotatingFileHandler) for h in root.handlers):
        return  # already configured by another entrypoint import

    if root.level == logging.NOTSET or root.level > log_level:
        root.setLevel(log_level)

    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    file_handler.setLevel(log_level)
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(console_level)
    console_handler.setFormatter(formatter)
    setattr(console_handler, _CONSOLE_MARKER, True)
    root.addHandler(console_handler)

    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(max(logging.WARNING, log_level))

    root.info("--- File logging initialized: %s ---", LOG_FILE)


def set_console_level(level: int) -> None:
    """Adjust verbosity of the console handler created by setup_file_logging."""
    for handler in logging.getLogger().handlers:
        if getattr(handler, _CONSOLE_MARKER, False):
            handler.setLevel(level)
