import logging
import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

# --- Load .env from the project root ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ModuleNotFoundError:  # pragma: no cover - dotenv is a declared dependency
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field

from .runner import run_pipeline
from .utility import get_run_status, init_db, update_run_status

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# Initialize DB on startup so the `runs` table exists
init_db()

app = FastAPI(title="AI Newsletter MAS Bridge", version="1.0.0")

# Allow the Next.js dev server (port 3000) to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
#  Pydantic models
# ---------------------------------------------------------------------------

class ProfilePayload(BaseModel):
    email: EmailStr
    technical_level: Literal["beginner", "intermediate", "expert"] = "intermediate"
    preferred_sources: List[str] = Field(default_factory=list)
    detailed_request: str


class MasSubmissionPayload(BaseModel):
    profile: ProfilePayload
    detailed_request: str
    current_date: Optional[str] = None


# ---------------------------------------------------------------------------
#  Background ADK runner — runs as an asyncio task in uvicorn's event loop
# ---------------------------------------------------------------------------

_run_logs: Dict[str, List[Dict[str, Any]]] = {}
MAX_TRACKED_RUNS = int(os.getenv("MAX_TRACKED_RUNS", "50"))



def _to_jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_to_jsonable(v) for v in value]
    if hasattr(value, "model_dump"):
        try:
            return _to_jsonable(value.model_dump())
        except Exception:
            pass
    if hasattr(value, "dict"):
        try:
            return _to_jsonable(value.dict())
        except Exception:
            pass
    return str(value)


def append_run_log(
    run_id: str,
    agent: str,
    message: str,
    kind: str = "text",
    label: Optional[str] = None,
    payload: Optional[Any] = None,
) -> None:
    global _run_logs
    current_logs = _run_logs.setdefault(run_id, [])
    event_index = len(current_logs) + 1
    current_logs.append(
        {
            "event_id": event_index,
            "kind": kind,
            "label": label or agent,
            "agent": agent,
            "message": message,
            "timestamp": datetime.utcnow().isoformat(),
            "payload": _to_jsonable(payload),
        }
    )

    # Bound memory: keep only the most recently started runs.
    if len(_run_logs) > MAX_TRACKED_RUNS:
        for stale_run in [rid for rid in _run_logs if rid != run_id][: len(_run_logs) - MAX_TRACKED_RUNS]:
            _run_logs.pop(stale_run, None)


def extract_trace_entries(event: Any) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    agent_name = getattr(event, "agent_name", None) or "AI Agent"

    content = getattr(event, "content", None)
    parts = getattr(content, "parts", None) if content else None

    if parts:
        for part in parts:
            function_call = getattr(part, "function_call", None)
            function_response = getattr(part, "function_response", None)
            text_value = getattr(part, "text", None)

            if function_call is not None:
                function_name = getattr(function_call, "name", None) or "tool_call"
                function_args = _to_jsonable(getattr(function_call, "args", None))
                entries.append(
                    {
                        "kind": "function_call",
                        "label": function_name,
                        "agent": agent_name,
                        "message": function_name,
                        "payload": function_args,
                    }
                )
                continue

            if function_response is not None:
                function_name = getattr(function_response, "name", None) or "tool_response"
                function_payload = _to_jsonable(getattr(function_response, "response", None))
                entries.append(
                    {
                        "kind": "function_response",
                        "label": function_name,
                        "agent": agent_name,
                        "message": function_name,
                        "payload": function_payload,
                    }
                )
                continue

            if text_value:
                entries.append(
                    {
                        "kind": "text",
                        "label": agent_name,
                        "agent": agent_name,
                        "message": text_value,
                        "payload": text_value,
                    }
                )

    actions = getattr(event, "actions", None)
    state_delta = None
    if actions is not None:
        state_delta = getattr(actions, "state_delta", None)
        if state_delta is None:
            state_delta = getattr(actions, "stateDelta", None)

    if state_delta:
        entries.append(
            {
                "kind": "state",
                "label": "State",
                "agent": agent_name,
                "message": "State updated",
                "payload": _to_jsonable(state_delta),
            }
        )

    if not entries:
        entries.append(
            {
                "kind": "event",
                "label": "Event",
                "agent": agent_name,
                "message": "Runner event",
                "payload": _to_jsonable(event),
            }
        )

    return entries

async def run_adk_agent_async(run_id: str, state_data: dict):
    """Run the ADK root_agent pipeline as a background task on uvicorn's event loop."""
    _run_logs[run_id] = []
    append_run_log(
        run_id,
        "System",
        "Run started. Initializing ADK pipeline...",
        kind="system",
        label="Lifecycle",
    )

    def on_event(event: Any) -> None:
        for trace_entry in extract_trace_entries(event):
            append_run_log(
                run_id,
                trace_entry.get("agent", "AI Agent"),
                trace_entry.get("message", ""),
                kind=trace_entry.get("kind", "event"),
                label=trace_entry.get("label"),
                payload=trace_entry.get("payload"),
            )

    try:
        update_run_status(run_id, "processing")
        append_run_log(run_id, "System", "Status changed to processing.", kind="system", label="Lifecycle")
        logger.info("[%s] Starting ADK root_agent...", run_id)

        result = await run_pipeline(state_data, run_id=run_id, on_event=on_event)

        newsletter_md = result.get("newsletter_md") or "No newsletter content generated. Check logs."
        update_run_status(run_id, "completed", newsletter_md)
        append_run_log(run_id, "System", "Run completed successfully.", kind="system", label="Lifecycle")
        logger.info("[%s] ADK pipeline completed successfully.", run_id)

    except Exception as e:
        logger.error("[%s] ADK pipeline failed: %s", run_id, e, exc_info=True)
        append_run_log(
            run_id,
            "System",
            f"Run failed: {str(e)}",
            kind="error",
            label="Lifecycle",
            payload={"error": str(e)},
        )
        update_run_status(run_id, "failed", str(e))


# ---------------------------------------------------------------------------
#  API Endpoints
# ---------------------------------------------------------------------------

# Keep strong references to background tasks to prevent garbage collection!
_running_tasks = set()

@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/submit")
async def submit_newsletter_request(payload: MasSubmissionPayload) -> dict:
    import asyncio

    if not payload.detailed_request.strip():
        raise HTTPException(status_code=400, detail="detailed_request is required")

    run_id = str(uuid.uuid4())
    run_date = payload.current_date or datetime.utcnow().date().isoformat()

    state_data = {
        "profile": payload.profile.model_dump(),
        "email": payload.profile.email,
        "detailed_request": payload.detailed_request,
        "current_date": run_date,
    }

    # Mark as queued in DB
    update_run_status(run_id, "queued")
    append_run_log(
        run_id,
        "System",
        "Run queued and waiting for processing.",
        kind="system",
        label="Lifecycle",
    )

    # Fire off the ADK pipeline as a background task in the same event loop
    task = asyncio.create_task(run_adk_agent_async(run_id, state_data))
    _running_tasks.add(task)
    task.add_done_callback(_running_tasks.discard)

    logger.info(f"[{run_id}] Queued and background task started.")

    return {
        "status": "accepted",
        "run_id": run_id,
    }


@app.get("/status/{run_id}")
def check_status(run_id: str) -> dict:
    status_info = get_run_status(run_id)
    if not status_info:
        raise HTTPException(status_code=404, detail="Run ID not found")

    response = {
        "run_id": run_id,
        "status": status_info["status"],
    }

    if status_info["status"] == "failed" and status_info.get("result_json"):
        response["error"] = status_info["result_json"]

    return response


@app.get("/newsletter/{run_id}")
def get_newsletter(run_id: str) -> dict:
    status_info = get_run_status(run_id)
    if not status_info:
        raise HTTPException(status_code=404, detail="Run ID not found")

    if status_info["status"] != "completed":
        raise HTTPException(status_code=400, detail="Newsletter generation not yet completed")

    return {
        "run_id": run_id,
        "newsletter_md": status_info["result_json"],
    }


@app.get("/logs/{run_id}")
def get_logs(run_id: str) -> dict:
    # Optional endpoint to fetch streaming logs of agent activities
    global _run_logs
    return {
        "run_id": run_id,
        "logs": _run_logs.get(run_id, [])
    }


# ---------------------------------------------------------------------------
#  Entry points: `genl-api`, `python -m ai_newsletter.bridge_api`, uvicorn
# ---------------------------------------------------------------------------

def main() -> None:
    import uvicorn

    host = os.getenv("BRIDGE_API_HOST", "127.0.0.1")
    port = int(os.getenv("BRIDGE_API_PORT", "8001"))
    print(f"🚀 Starting AI Newsletter Bridge API on http://{host}:{port}")
    # reload=False so file changes don't kill running agent tasks
    uvicorn.run(app, host=host, port=port, reload=False)


if __name__ == "__main__":
    main()

