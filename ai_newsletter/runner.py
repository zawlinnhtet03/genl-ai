"""Shared ADK runner used by the CLI, the bridge API and the inbox worker."""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Callable, Dict, Optional

from google.adk.runners import Runner
from google.adk.sessions import InMemorySessionService
from google.genai import types

from .utility import newsletter_dict_to_markdown

logger = logging.getLogger(__name__)

APP_NAME = "AI_Newsletter"
EventCallback = Callable[[Any], None]


def build_initial_state(
    *,
    email: str,
    detailed_request: str,
    current_date: Optional[str] = None,
    profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Assemble the session state the root agent expects."""
    run_date = current_date or datetime.utcnow().date().isoformat()
    profile_data = dict(profile or {})
    profile_data.setdefault("email", email)
    profile_data.setdefault("detailed_request", detailed_request)
    return {
        "profile": profile_data,
        "email": email,
        "detailed_request": detailed_request,
        "current_date": run_date,
    }


def _state_to_dict(state: Any) -> Dict[str, Any]:
    if state is None:
        return {}
    if hasattr(state, "to_dict"):
        try:
            return dict(state.to_dict())
        except Exception:  # pragma: no cover - defensive
            pass
    try:
        return dict(state)
    except Exception:  # pragma: no cover - defensive
        return {}


async def run_pipeline(
    state_data: Dict[str, Any],
    *,
    run_id: Optional[str] = None,
    on_event: Optional[EventCallback] = None,
) -> Dict[str, Any]:
    """Run the full root agent pipeline and return the final session state.

    Returns a dict with `run_id`, `state`, `newsletter_md` and `final_response_text`.
    """
    # Imported lazily so `genl-run --help` does not build the whole agent graph.
    from .agent import root_agent

    session_id = run_id or str(uuid.uuid4())
    user_id = str(state_data.get("email") or "local_user")
    session_service = InMemorySessionService()
    runner = Runner(agent=root_agent, app_name=APP_NAME, session_service=session_service)

    await session_service.create_session(
        app_name=APP_NAME,
        user_id=user_id,
        session_id=session_id,
        state=state_data,
    )

    user_message = state_data.get("detailed_request") or "Generate the newsletter."
    content = types.Content(role="user", parts=[types.Part.from_text(text=user_message)])

    final_response_text = ""
    async for event in runner.run_async(user_id=user_id, session_id=session_id, new_message=content):
        if on_event is not None:
            try:
                on_event(event)
            except Exception:  # tracing must never break the run
                logger.exception("[%s] event callback failed", session_id)
        if event.is_final_response() and event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    final_response_text += part.text

    session = await session_service.get_session(app_name=APP_NAME, user_id=user_id, session_id=session_id)
    state = _state_to_dict(getattr(session, "state", None))

    newsletter_md = state.get("newsletter_md_text") or ""
    if not newsletter_md:
        newsletter_md = newsletter_dict_to_markdown(state.get("newsletter_updated") or {})
        if newsletter_md:
            state["newsletter_md_text"] = newsletter_md
    if not newsletter_md:
        newsletter_md = final_response_text

    return {
        "run_id": session_id,
        "user_id": user_id,
        "state": state,
        "newsletter_md": newsletter_md,
        "final_response_text": final_response_text,
    }
