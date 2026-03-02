import json
import sys
import uuid
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

# --- Load .env from the project root (news-mas2/.env) ---
# This is critical: adk web does this automatically, but we must do it manually.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
    print(f"✅ Loaded .env from {PROJECT_ROOT / '.env'}")
except ImportError:
    # Fallback: manually parse .env if python-dotenv is not installed
    import os
    env_path = PROJECT_ROOT / ".env"
    if env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" in line:
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip('"').strip("'")
                os.environ.setdefault(key, value)
        print(f"✅ Loaded .env (fallback) from {env_path}")

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, EmailStr, Field

# Ensure the AI_Newsletter package is importable.
sys.path.insert(0, str(PROJECT_ROOT))

from AI_Newsletter.utility import update_run_status, get_run_status, init_db  # noqa: E402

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

_run_logs = {}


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
    _run_logs.setdefault(run_id, []).append(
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
    """
    Runs the full ADK root_agent pipeline as a background asyncio task.
    This shares uvicorn's event loop, so all async ADK calls work correctly.
    """
    global _run_logs
    _run_logs[run_id] = []
    append_run_log(
        run_id,
        "System",
        "Run started. Initializing ADK pipeline...",
        kind="system",
        label="Lifecycle",
    )
    
    try:
        update_run_status(run_id, "processing")
        logger.info(f"[{run_id}] Starting ADK root_agent...")
        append_run_log(
            run_id,
            "System",
            "Status changed to processing.",
            kind="system",
            label="Lifecycle",
        )

        # Import via the package so relative imports inside agent.py work
        from AI_Newsletter.agent import root_agent
        from google.adk.runners import Runner
        from google.adk.sessions import InMemorySessionService
        from google.genai import types

        APP_NAME = "AI_Newsletter"
        USER_ID = state_data.get("email", "web_user")
        SESSION_ID = run_id

        session_service = InMemorySessionService()
        runner = Runner(
            agent=root_agent,
            app_name=APP_NAME,
            session_service=session_service,
        )

        # Create session with initial state from the web form
        await session_service.create_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=SESSION_ID,
            state=state_data,
        )

        # Build the user message from the detailed request
        user_message = state_data.get("detailed_request", "Generate newsletter")
        content = types.Content(
            role="user",
            parts=[types.Part.from_text(text=user_message)],
        )

        # Run the agent and collect the final response
        final_response_text = ""
        async for event in runner.run_async(
            user_id=USER_ID,
            session_id=SESSION_ID,
            new_message=content,
        ):
            agent_name = getattr(event, "agent_name", "AI Agent")
            trace_entries = extract_trace_entries(event)
            for trace_entry in trace_entries:
                append_run_log(
                    run_id,
                    trace_entry.get("agent", agent_name),
                    trace_entry.get("message", ""),
                    kind=trace_entry.get("kind", "event"),
                    label=trace_entry.get("label"),
                    payload=trace_entry.get("payload"),
                )
            
            if event.is_final_response():
                if event.content and event.content.parts:
                    for part in event.content.parts:
                        if part.text:
                            final_response_text += part.text

            logger.info(f"[{run_id}] {agent_name}: captured {len(trace_entries)} trace event(s)")

        # Try to get the markdown from session state
        updated_session = await session_service.get_session(
            app_name=APP_NAME,
            user_id=USER_ID,
            session_id=SESSION_ID,
        )

        newsletter_md = ""
        if updated_session and updated_session.state:
            newsletter_md = updated_session.state.get("newsletter_md_text", "")

        if not newsletter_md:
            newsletter_md = final_response_text or "No newsletter content generated. Check logs."

        update_run_status(run_id, "completed", newsletter_md)
        append_run_log(
            run_id,
            "System",
            "Run completed successfully.",
            kind="system",
            label="Lifecycle",
        )
        logger.info(f"[{run_id}] ADK pipeline completed successfully.")

    except Exception as e:
        logger.error(f"[{run_id}] ADK pipeline failed: {e}", exc_info=True)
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
#  Entry point — just run: python bridge_api.py
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn
    print("🚀 Starting AI Newsletter Bridge API on http://localhost:8001")
    # reload=False so that file changes don't kill running agent tasks
    uvicorn.run("bridge_api:app", host="0.0.0.0", port=8001, reload=False)
