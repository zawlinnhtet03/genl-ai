import json
import logging
import sys
import time
from pathlib import Path

# Ensure sibling modules are importable when running with:
#   python run_worker.py   (cwd = AI_Newsletter/)
sys.path.insert(0, str(Path(__file__).resolve().parent))

from utility import update_run_status, init_db  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

INBOX_DIR = Path(__file__).resolve().parent.parent / "mas_inbox"
INBOX_DIR.mkdir(exist_ok=True)


def process_inbox():
    logging.info(f"Starting worker. Polling {INBOX_DIR}")
    init_db()

    while True:
        try:
            # Get all JSON files in the inbox
            json_files = list(INBOX_DIR.glob("*.json"))

            if not json_files:
                time.sleep(3)
                continue

            # Process the first file
            target_file = sorted(json_files)[0]
            logging.info(f"Picked up job file: {target_file.name}")

            with open(target_file, "r", encoding="utf-8") as f:
                payload = json.load(f)

            run_id = payload.get("run_id")
            state_data = payload.get("state", {})

            if not run_id:
                logging.error(f"No run_id in {target_file}. Removing.")
                target_file.unlink()
                continue

            # Set status to processing
            update_run_status(run_id, "processing")

            # ---- Execute the ADK agent ----
            # Lazy import so the heavy ADK stack only loads when we actually run
            from agent import root_agent  # noqa: E402

            logging.info(f"Running root_agent for {run_id}...")
            final_state = root_agent.run(state_data)
            logging.info(f"Completed root_agent for {run_id}.")

            # Get the final markdown string
            final_markdown = final_state.get(
                "newsletter_md_text",
                "No markdown generated. Check logs.",
            )

            # Set status to completed and save the result
            update_run_status(run_id, "completed", final_markdown)

            # Delete the processed file
            target_file.unlink()

        except Exception as e:
            logging.error(f"Error in worker loop: {e}", exc_info=True)
            if "run_id" in dir() and run_id:  # type: ignore[possibly-undefined]
                update_run_status(run_id, "failed", str(e))
            if "target_file" in dir() and target_file.exists():  # type: ignore[possibly-undefined]
                target_file.with_suffix(".error").write_text(str(e))
                target_file.unlink()

            time.sleep(5)


if __name__ == "__main__":
    process_inbox()
