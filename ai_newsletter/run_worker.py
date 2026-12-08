"""File-inbox worker: executes queued newsletter jobs without any HTTP layer.

Drop a JSON file in ./mas_inbox:
    {"run_id": "abc123", "state": {"email": "...", "detailed_request": "...", "current_date": "2026-01-01"}}

Run with:
    uv run genl-worker
    uv run python -m ai_newsletter.run_worker
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from pathlib import Path
from typing import Optional

from .runner import build_initial_state, run_pipeline
from .utility import init_db, update_run_status

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ai_newsletter.worker")

REPO_ROOT = Path(__file__).resolve().parent.parent
INBOX_DIR = Path(os.getenv("MAS_INBOX_DIR", REPO_ROOT / "mas_inbox"))


def _state_from_payload(payload: dict) -> dict:
    state = payload.get("state")
    if isinstance(state, dict) and state:
        return state
    profile = payload.get("profile") or {}
    return build_initial_state(
        email=payload.get("email") or profile.get("email") or "demo@example.com",
        detailed_request=payload.get("detailed_request") or "Generate the newsletter.",
        current_date=payload.get("current_date"),
        profile=profile,
    )


def _process_file(target_file: Path) -> None:
    run_id: Optional[str] = None
    with open(target_file, "r", encoding="utf-8") as f:
        payload = json.load(f)

    run_id = payload.get("run_id")
    if not run_id:
        logger.error("No run_id in %s — removing.", target_file.name)
        target_file.unlink()
        return

    update_run_status(run_id, "processing")
    logger.info("Running root_agent for %s...", run_id)

    try:
        result = asyncio.run(run_pipeline(_state_from_payload(payload), run_id=run_id))
    except Exception as exc:
        logger.error("Run %s failed: %s", run_id, exc, exc_info=True)
        update_run_status(run_id, "failed", str(exc))
        target_file.with_suffix(".error").write_text(str(exc), encoding="utf-8")
        target_file.unlink()
        return

    newsletter_md = result.get("newsletter_md") or "No markdown generated. Check logs."
    update_run_status(run_id, "completed", newsletter_md)
    target_file.unlink()
    logger.info("Completed %s (%d chars).", run_id, len(newsletter_md))


def process_inbox(poll_seconds: float = 3.0, max_iterations: Optional[int] = None) -> None:
    logger.info("Starting worker. Polling %s", INBOX_DIR)
    init_db()
    INBOX_DIR.mkdir(exist_ok=True)

    iterations = 0
    while True:
        if max_iterations is not None and iterations >= max_iterations:
            return
        iterations += 1

        try:
            json_files = sorted(INBOX_DIR.glob("*.json"))
            if not json_files:
                time.sleep(poll_seconds)
                continue

            target_file = json_files[0]
            logger.info("Picked up job file: %s", target_file.name)
            _process_file(target_file)

        except Exception as exc:
            logger.error("Error in worker loop: %s", exc, exc_info=True)
            time.sleep(5)


def main() -> None:
    process_inbox()


if __name__ == "__main__":
    main()
