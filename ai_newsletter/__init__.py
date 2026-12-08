"""AI newsletter multi-agent pipeline built on Google ADK."""

from pathlib import Path

# Load .env from the repo root before any agent module reads os.getenv().
# ADK's `adk web` does this for us; every other entrypoint needs it here.
try:
    from dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ModuleNotFoundError:  # pragma: no cover - dotenv is a declared dependency
    pass

from .agent import root_agent

__all__ = ["root_agent"]
