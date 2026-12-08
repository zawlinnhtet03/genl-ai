import json
import logging
import os
import re
import smtplib
import sqlite3
import time
import unicodedata
import uuid
from datetime import datetime
from email.message import EmailMessage
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup, Comment
from google.adk.agents.callback_context import CallbackContext
from google.adk.models import LlmResponse
from google.genai import types
from tavily import TavilyClient

logger = logging.getLogger(__name__)

# ----------------------------
#  HTML parsing / content utils
# ----------------------------

CONTENT_HINTS = [
    "article", "main", "content", "post", "entry", "body-content",
    "post-content", "article-body", "main-content", "StoryBodyCompanion",
    "Section1", "RichText", "td-post-content",
]



def safe_json_loads(text: str) -> Any:
    """
    More lenient JSON loader:
      - strips ```json fences
      - fixes some unsafe backslashes
      - strips control chars if first parse fails
    """
    text = text.strip()
    text = re.sub(r"^```(json)?", "", text)
    text = re.sub(r"```$", "", text)

    text = re.sub(
        r'\\(?!["\\/bfnrtu])',
        r"\\\\",
        text,
    )

    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        print("Decode failed:", e)
        print("Trying lenient mode...")

    text = re.sub(r"[\x00-\x1F]+", "", text)
    return json.loads(text)


def _to_text(value: Any, default: str = "") -> str:
    if value is None:
        return default
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(str(item) for item in value if item is not None)
    if isinstance(value, dict):
        try:
            return json.dumps(value, ensure_ascii=False)
        except Exception:
            return str(value)
    return str(value)


def _to_list(value: Any) -> List[Any]:
    if isinstance(value, list):
        return value
    if value is None:
        return []
    return [value]


def tavily_search(queries: List[Any]) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []

    api_key = os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        return results

    client = TavilyClient(api_key=api_key)

    from datetime import datetime, timedelta
    # Results older than this are dropped. Keep it in sync with the request window
    # via SEARCH_LOOKBACK_DAYS (the LLM also puts the date range in each query).
    cutoff_days = int(os.getenv("SEARCH_LOOKBACK_DAYS", "30"))
    cutoff_date = datetime.now() - timedelta(days=cutoff_days)

    for q in queries:
        topic = None
        query = None

        if isinstance(q, str):
            query = q
            topic = q
        elif isinstance(q, dict):
            query = q.get("query") or q.get("topic") or q.get("q")
            topic = q.get("topic") or query

        if not query:
            continue

        try:
            resp = client.search(query=query, max_results=1)
        except Exception:
            continue

        items = []
        if isinstance(resp, dict):
            items = resp.get("results") or []

        if not items:
            continue

        item = items[0] if isinstance(items, list) else None
        if not isinstance(item, dict):
            continue

        url = item.get("url")
        if not url:
            continue
        title = item.get("title") or item.get("content") or query
        snippet = item.get("content") or ""

        # Date filtering
        publish_date_str = item.get("published_date") or item.get("date") or ""
        publish_date = None
        if publish_date_str:
            try:
                publish_date = datetime.fromisoformat(publish_date_str[:10])
            except Exception:
                publish_date = None
        if publish_date and publish_date < cutoff_date:
            continue  # Skip old news

        results.append(
            {
                "topic": topic,
                "title": title,
                "url": url,
                "publish_date": publish_date_str,
                "short_summary": snippet,
            }
        )

    return results

def save_state_after_agent_callback(callback_context: CallbackContext) -> None:
    """Optionally dump session state to disk for debugging (opt-in via AGENT_STATE_DUMP=1)."""

    if "current_date" not in callback_context.state:
        callback_context.state["current_date"] = str(datetime.utcnow().date())

    if os.getenv("AGENT_STATE_DUMP", "0").lower() not in ("1", "true", "yes"):
        return

    state_dict = callback_context.state.to_dict()
    logger.debug("[state] %s keys: %s", callback_context.agent_name, list(state_dict.keys()))

    dump_dir = Path(os.getenv("AGENT_STATE_DIR", str(Path(__file__).resolve().parent.parent / ".runs")))
    dump_dir.mkdir(parents=True, exist_ok=True)
    filename_base = dump_dir / f"agent_state_{callback_context.agent_name}"
    try:
        with open(f"{filename_base}.json", "w", encoding="utf-8") as f:
            json.dump(state_dict, f, indent=2, ensure_ascii=False, default=str)
    except Exception:
        with open(f"{filename_base}.txt", "w", encoding="utf-8") as f:
            f.write(str(state_dict))


def update_agent_state_for_clarification(callback_context):
    clarification = callback_context.state.get("request_clarification")
    if isinstance(clarification, str):
        try:
            clarification = safe_json_loads(clarification)
        except Exception:
            clarification = None
    if not isinstance(clarification, dict):
        return

    clarifications_needed = clarification.get("clarifications_needed", []) or []
    questions = [item.get("question", "") for item in clarifications_needed if isinstance(item, dict)]
    answers = [
        item.get("answer", "")
        for item in clarifications_needed
        if isinstance(item, dict) and len(str(item.get("answer") or "")) > 1
    ]
    if len(questions) > 0:
        if len(answers) > 0:
            callback_context.state["formatted_questions"] = (
                "Based on your input, the updated request is: " + clarification.get("detailed_request", "")
            )
        else:
            callback_context.state["formatted_questions"] = [f"Question {q}\n " for q in questions]


def update_agent_state_for_profile(callback_context: CallbackContext) -> None:
    """
    Normalize `state['profile']` to a dict and expose detailed_request in state.
    This is used as an after_agent_callback for the profile agent.
    """
    profile_raw = callback_context.state.get("profile")
    if profile_raw is None:
        print("[profile_callback] No 'profile' key found in state")
        return

    if isinstance(profile_raw, dict):
        profile_data = profile_raw
    else:
        try:
            profile_data = safe_json_loads(profile_raw)
        except Exception as e:
            print(f"Error parsing JSON from profile_agent: {e}")
            print(f"Raw output: {profile_raw}")
            return

    # Prefer the recipient supplied by the caller (API/CLI state) over the model's guess,
    # which tends to echo the example address from the prompt.
    state_email = str(callback_context.state.get("email") or "").strip()
    llm_email = str(profile_data.get("email") or "").strip()
    candidate_email = state_email if "@" in state_email else llm_email

    merged_profile: Dict[str, Any] = {}
    init_db()
    if candidate_email and "@" in candidate_email:
        existing_profile = load_user_profile(candidate_email)
        if isinstance(existing_profile, dict):
            merged_profile.update(existing_profile)

    if isinstance(profile_data, dict):
        merged_profile.update({k: v for k, v in profile_data.items() if v is not None})

    merged_profile["email"] = candidate_email or str(merged_profile.get("email") or "").strip()
    if "technical_level" not in merged_profile or not merged_profile.get("technical_level"):
        merged_profile["technical_level"] = "intermediate"
    if "preferred_sources" not in merged_profile or not isinstance(merged_profile.get("preferred_sources"), list):
        merged_profile["preferred_sources"] = []
    if "detailed_request" not in merged_profile or not merged_profile.get("detailed_request"):
        merged_profile["detailed_request"] = "No request found"

    callback_context.state["profile"] = merged_profile
    callback_context.state["email"] = merged_profile["email"]
    callback_context.state["detailed_request"] = merged_profile["detailed_request"]

    if merged_profile["email"] and "@" in merged_profile["email"]:
        save_user_profile(merged_profile)
    save_state_after_agent_callback(callback_context)

def update_agent_state_for_recommender(callback_context: CallbackContext) -> None:
    """
    Normalize `state['profile']` to a dict and expose detailed_request in state.
    This is used as an after_agent_callback for the profile agent.
    """
    refined_topics = callback_context.state.get("refined_topics")
    if refined_topics is None:
        print("[profile_callback] No 'refined_topics' key found in state")
        return

    existing_request = str(callback_context.state.get("detailed_request") or "").strip()

    if isinstance(refined_topics, dict):
        updated_request = str(refined_topics.get("detailed_request_updated") or "").strip()
    else:
        try:
            parsed = safe_json_loads(str(refined_topics))
            updated_request = str(parsed.get("detailed_request_updated") or "").strip() if isinstance(parsed, dict) else ""
        except Exception as e:
            print(f"Error parsing JSON from refined_topics: {e}")
            print(f"Raw output: {refined_topics}")
            updated_request = ""

    if not updated_request:
        updated_request = existing_request

    profile_raw = callback_context.state.get("profile")
    if isinstance(profile_raw, dict):
        profile_data = profile_raw
    else:
        try:
            profile_data = safe_json_loads(profile_raw) if profile_raw is not None else {}
        except Exception as e:
            print(f"Error parsing JSON from state['profile']: {e}")
            print(f"Raw output: {profile_raw}")
            profile_data = {}

    if isinstance(profile_data, dict):
        if updated_request:
            profile_data["detailed_request"] = updated_request
    callback_context.state["profile"] = profile_data
    if updated_request:
        callback_context.state["detailed_request"] = updated_request

    save_state_after_agent_callback(callback_context)



def update_agent_state_planner(callback_context: CallbackContext):
    plan = callback_context.state.get("plan")
    if isinstance(plan, str):
        try:
            plan = safe_json_loads(plan)
        except Exception:
            plan = None
    if isinstance(plan, dict):
        callback_context.state["search_queries"] = plan.get("search_queries", [])
        prompts = plan.get("task_delegation_plan", {}) or {}
        callback_context.state["executive_summary_agent_prompt"] = prompts.get("executive_summary_agent", "")
        callback_context.state["section_outline"] = plan.get("section_outline", {})

    save_state_after_agent_callback(callback_context)



# for fetch web pages

def clean_text(txt: str) -> str:
    """Collapse whitespace and trim."""
    return re.sub(r"\s+", " ", txt).strip()


def extract_main_content(soup: BeautifulSoup, page_title: str | None = None) -> str:
    """Extract main article-like content from HTML soup."""
    # Remove noisy tags/sections
    for tag in soup(["script", "style", "noscript", "header", "footer", "nav", "aside"]):
        tag.decompose()

    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    body = soup.body or soup

    # Try structural candidates first
    candidates: List[Tuple[int, str]] = []
    for tag in body.find_all():
        id_class = " ".join((tag.get("id") or "").split() + (tag.get("class") or []))
        if any(hint.lower() in id_class.lower() for hint in CONTENT_HINTS):
            txt = clean_text(tag.get_text(" ", strip=True))
            if len(txt) > 300:
                candidates.append((len(txt), txt))

    if candidates:
        candidates.sort(reverse=True)
        return candidates[0][1]

    # Fallback: text-dense blocks
    blocks: List[Tuple[int, str]] = []
    for tag in body.find_all(["div", "section", "article", "p"]):
        txt = clean_text(tag.get_text(" ", strip=True))
        if len(txt) > 200:
            blocks.append((len(txt), txt))

    if blocks:
        blocks.sort(reverse=True)
        best = blocks[0][1]
        if page_title:
            keywords = [w.lower() for w in page_title.split() if len(w) > 4]
            filtered = "\n".join(
                p for p in best.split(". ") if any(k in p.lower() for k in keywords)
            )
            if len(filtered) > 0.3 * len(best):
                return filtered
        return best

    return clean_text(body.get_text(" ", strip=True))


def fetch_page_details(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Fetch detailed information for a list of web pages.

    Each `page` dict is expected to contain:
      - topic
      - title
      - url
      - uuid
    this function issues HTTP GET
    requests to retrieve each page, then parses its HTML content to
    extract useful metadata.

    Only MAX_PAGES pages are fetched per run so the summarizer's single JSON
    response can stay inside its token budget.

    Returns a dictionary with the value having a list of dictionaries, each containing:

      - topic: the topic/category associated with the page  
      - google_title: the title as returned by Google Search  
      - final_url: the final_url of the page  
      - uuid: unique identification passed from the input
      - page_title: the content of the HTML <title> tag (if available)  
      - summary: the first several paragraph text, trimmed of whitespace  
      - full_text: the entire visible textual content of the page  

    In case of an error fetching or parsing a page, the dictionary will
    include an 'error' field with an error message.

    Args:
        pages (list[dict]): A list of dictionaries, each describing a page.
            Expected keys:
              - 'topic' (str): The topic associated with this page.
              - 'title' (str): The title from Google search.
              - 'url' (str): The URL of the page.
              - 'uuid' (str): The unique identification of the page

    Returns:
        Dict[str, str in json format].

    Raises:
        None: All network or parsing errors are caught and encoded in the
        result list as error messages.
    """
    results: List[Dict[str, Any]] = []

    max_pages = int(os.getenv("MAX_PAGES", "8"))
    if isinstance(pages, list) and len(pages) > max_pages:
        logger.info("Capping page fetches at %d (received %d)", max_pages, len(pages))
        pages = pages[:max_pages]

    for page in pages:
        topic = page.get("topic")
        title = page.get("title")
        url = page.get("url")
        page_uuid = page.get("uuid")

        try:
            resp = requests.get(url, timeout=5)
            resp.raise_for_status()
            final_url = resp.url
        except Exception:
            # unreachable
            # results.append({
            #     "topic": topic,
            #     "google_title": title,
            #     "url": url,
            #     "uuid": uuid,
            #     "error": "Failed initial GET"
            # })
            continue

        try:
            resp = requests.get(final_url, timeout=6)
            resp.raise_for_status()
            html = resp.text
            soup = BeautifulSoup(html, "html.parser")

            canonical_tag = soup.find("link", rel="canonical")
            canonical_url = (
                canonical_tag["href"]
                if canonical_tag is not None and canonical_tag.has_attr("href")
                else None
            )

            page_title_tag = soup.title
            page_title = str(page_title_tag.string).strip() if page_title_tag and page_title_tag.string else None
            main_text = extract_main_content(soup, page_title=page_title)
            summary = str(main_text[:1000])
            # Truncate: the summarizer gets one prompt per run, so an unbounded
            # full_text per page quickly exhausts the context and output budget.
            max_chars = int(os.getenv("MAX_PAGE_CHARS", "8000"))
            full_text = main_text[:max_chars]

            results.append(
                {
                    "topic": topic,
                    "google_title": title,
                    "url": url,
                    "uuid": page_uuid,
                    "final_url": final_url,
                    "canonical_url": canonical_url,
                    "page_title": page_title,
                    "summary": summary,
                    "full_text": full_text,
                }
            )
        except Exception as e:
            print(f"Error fetching content for {final_url}: {e}")
            # results.append({
            #     "topic": topic,
            #     "google_title": title,
            #     "url": url,
            #     "uuid": uuid,
            #     "final_url": final_url,
            #     "canonical_url": '',
            #     "page_title": '',
            #     "summary": '',
            #     "full_text": '',
            #     "error": str(e),
            # })

    return results


def skip_without_feedback(callback_context: CallbackContext):
    """FeedbackAgent only runs when there is real feedback to process.

    Returning Content from a before_agent_callback skips the agent entirely, so a
    normal newsletter request no longer gets treated as feedback.
    """
    if str(callback_context.state.get("user_feedback") or "").strip():
        return None

    profile = callback_context.state.get("profile") or {}
    text = json.dumps(profile, ensure_ascii=False) if isinstance(profile, dict) else str(profile)
    return types.Content(role="model", parts=[types.Part.from_text(text=text)])


EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")


def guard_newsletter_request(callback_context: CallbackContext):
    """Entry check: the pipeline only runs for a real request with a known recipient.

    Returns assistant Content (which skips the whole pipeline) instead of raising,
    so the UI shows a short prompt asking for what is missing rather than a stack
    trace. The recipient must never fall back to the prompt's `user@example.com`.
    """
    min_words = int(os.getenv("MIN_REQUEST_WORDS", "3"))
    state = callback_context.state

    request = str(state.get("detailed_request") or "").strip()
    user_content = getattr(callback_context, "user_content", None)
    parts = getattr(user_content, "parts", None) or []
    message = " ".join(part.text for part in parts if getattr(part, "text", None)).strip()

    candidate = request or message
    words = [w for w in candidate.split() if any(ch.isalnum() for ch in w)]

    email = str(state.get("email") or "").strip()
    if "@" not in email:
        match = EMAIL_RE.search(candidate)
        if match:
            email = match.group(0)
            state["email"] = email

    # Optional configured default recipient, so the UI doesn't have to ask every turn.
    if "@" not in email:
        fallback = str(os.getenv("NEWSLETTER_TO_EMAIL") or "").strip()
        if "@" in fallback:
            email = fallback
            state["email"] = email

    has_request = len(words) >= min_words
    has_email = "@" in email

    if has_request and has_email:
        return None

    missing = []
    if not has_request:
        missing.append(f"what the newsletter should cover (at least {min_words} words)")
    if not has_email:
        missing.append("the recipient email address")

    prompt = (
        "I didn't start a newsletter run. Please send "
        + " and ".join(missing)
        + ".\n\nExample: `me@example.com — AI agent frameworks, past 14 days`"
    )
    logger.info("Guard skipped the run: missing %s", ", ".join(missing))
    return types.Content(role="model", parts=[types.Part.from_text(text=prompt)])



def planner_before_agent_callback(callback_context: CallbackContext) -> None:
    """
    Guard before planner agent: ensure clarifications are done.
    Raises RuntimeError to pause pipeline if requirement step not completed.
    """
    state_dict = callback_context.state.to_dict()
    print(
        f"[planner_before_agent_callback] Current session state: {state_dict.keys()}"
    )

    clarifications = callback_context.state.get("request_clarification", {})
    request_clarification_done = clarifications.get("request_clarification_done", False)

    if not clarifications or not request_clarification_done:
        raise RuntimeError("Pipeline paused: requirement_agent needs clarifications")
    else:
        callback_context.state["detailed_request"] = clarifications.get(
            "detailed_request", ""
        )

def writer_before_agent_callback(callback_context):
    """Guard + metrics for the writer.

    - ensures the executive summary finished (raises to pause the pipeline otherwise)
    - increments loop iteration and stashes start_time for latency measurement
    """
    state = callback_context.state

    executive_summary = state.get("executive_summary", {})
    if isinstance(executive_summary, str):
        try:
            executive_summary = safe_json_loads(executive_summary)
        except Exception:
            executive_summary = {}
    if not (isinstance(executive_summary, dict) and executive_summary.get("summary_done", False)):
        raise RuntimeError("Pipeline paused: executive summary is still pending!")

    state["loop_iteration"] = int(state.get("loop_iteration", 0)) + 1
    metrics = state.setdefault("metrics", {})
    writer_metrics = metrics.setdefault("NewsletterWriter", {})
    writer_metrics["iteration"] = state["loop_iteration"]
    writer_metrics["start_time"] = time.time()

def prepare_verify_pairs(callback_context):
    state = callback_context.state

    newsletter_raw = state.get("newsletter_result")
    if isinstance(newsletter_raw, dict):
        newsletter = newsletter_raw
    elif isinstance(newsletter_raw, str):
        try:
            parsed_newsletter = safe_json_loads(newsletter_raw)
            newsletter = parsed_newsletter if isinstance(parsed_newsletter, dict) else {}
        except Exception:
            newsletter = {}
    else:
        newsletter = {}

    exec_summary = state.get("executive_summary") or {}

    # Adjust to your actual schemas
    # Assume newsletter_result["executive_summary"] is a list of items
    # and exec_summary["items"] (or similar) is the list of article summaries.

    newsletter_items = newsletter.get("executive_summary", []) or []
    source_items = exec_summary.get("items", []) or exec_summary or []

    # Build a simple uuid -> summary text mapping
    source_by_uuid = {}
    if isinstance(source_items, list):
        for s in source_items:
            if isinstance(s, dict):
                uid = str(s.get("uuid") or "")
                if uid:
                    # choose the key that holds the dense summary
                    source_by_uuid[uid] = s.get("summary") or ""

    verification_pairs = []

    for item in newsletter_items:
        if not isinstance(item, dict):
            continue
        uuid = str(item.get("uuid") or "")
        sentence = item.get("body") or item.get("heading") or ""
        if not uuid or not sentence:
            continue

        reference = source_by_uuid.get(uuid, "")
        if not reference:
            # fallback to body itself if we have nothing
            reference = item.get("body", "")
        if not reference:
            continue

        verification_pairs.append(
            {
                "uuid": uuid,
                "sentence": sentence,
                "reference": reference,
            }
        )

    state["verification_pairs"] = verification_pairs
    return None


def newsletter_dict_to_markdown(out: Dict[str, Any]) -> str:
    """Render a newsletter dict (`newsletter_updated` / `newsletter_result`) as Markdown."""
    if not isinstance(out, dict) or not out:
        return ""

    md_lines: List[str] = []

    md_lines.append(f"# {_to_text(out.get('newsletter_title'))}\n")
    md_lines.append(f"*Date: {_to_text(out.get('date'))}*\n")
    md_lines.append(f"**{_to_text(out.get('short_blurb'))}**\n")

    md_lines.append("## Executive Summary\n")
    for item in _to_list(out.get("executive_summary")):
        if not isinstance(item, dict):
            continue
        md_lines.append(f"### {_to_text(item.get('heading'))}\n")
        md_lines.append(_to_text(item.get("body")) + "\n")

    md_lines.append("## Business & Industry Insights\n")
    for item in _to_list(out.get("business_implications")):
        if not isinstance(item, dict):
            continue
        md_lines.append(f"### {_to_text(item.get('heading'))}\n")
        md_lines.append(_to_text(item.get("body")) + "\n")

    md_lines.append("## TL;DR\n")
    md_lines.append(_to_text(out.get("tl_dr")) + "\n")

    md_lines.append("## Citations / Sources\n")
    for c in _to_list(out.get("citations")):
        md_lines.append(f"- {_to_text(c)}")

    md_lines.append("\n## Call to Action\n")
    md_lines.append(_to_text(out.get("call_to_action")) + "\n")

    md_text = "\n".join(md_lines)
    return md_text


def after_agent_callback_save_md(callback_context: CallbackContext) -> None:
    """Render `state['newsletter_updated']` to Markdown, persist it and expose it in state."""
    md_text = newsletter_dict_to_markdown(callback_context.state.get("newsletter_updated"))
    if not md_text:
        return

    try:
        session_id = callback_context._invocation_context.session.id
    except Exception:
        session_id = "local"

    output_dir = Path(
        os.getenv("NEWSLETTER_OUTPUT_DIR", str(Path(__file__).resolve().parent.parent / "newsletters"))
    )
    ts = int(time.time())
    filename = output_dir / f"newsletter_{session_id}_{ts}.md"

    try:
        output_dir.mkdir(parents=True, exist_ok=True)
        filename.write_text(md_text, encoding="utf-8")
        callback_context.state["newsletter_md_path"] = str(filename)
    except Exception as e:
        callback_context.state["newsletter_md_error"] = str(e)

    callback_context.state["newsletter_md_text"] = md_text


def apply_verification_updates(
    callback_context: CallbackContext,
    section_keys_with_items: List[str] | None = None,
) -> None:
    """
    Apply verification result to newsletter: replace inaccurate sentences
    using 'modified_version' where accuracy_or_not is False.
    """
    import copy as _copy

    def normalize_verification_result(raw_result: Any) -> List[Dict[str, Any]]:
        if raw_result is None:
            return []

        parsed: Any = raw_result

        if isinstance(raw_result, str):
            text = raw_result.strip()
            if not text:
                return []
            try:
                parsed = safe_json_loads(text)
            except Exception:
                return []

        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]

        if isinstance(parsed, dict):
            output_items = parsed.get("VerificationOutput")
            if isinstance(output_items, list):
                return [item for item in output_items if isinstance(item, dict)]
            return []

        return []

    newsletter = callback_context.state.get("newsletter_result", {})
    verification_result = callback_context.state.get("verification_result")
    verifications = normalize_verification_result(verification_result)

    if not isinstance(newsletter, dict):
        callback_context.state["newsletter_updated"] = {}
        callback_context.state["newsletter_changes"] = [
            {
                "replaced": False,
                "note": "newsletter_result is not a dict; skipped verification updates",
            }
        ]
        after_agent_callback_save_md(callback_context)
        save_state_after_agent_callback(callback_context)
        return

    if not verifications:
        callback_context.state["newsletter_updated"] = _copy.deepcopy(newsletter)
        callback_context.state["newsletter_changes"] = [
            {
                "replaced": False,
                "note": "verification_result missing/invalid JSON; preserved original newsletter",
            }
        ]
        after_agent_callback_save_md(callback_context)
        save_state_after_agent_callback(callback_context)
        return

    if section_keys_with_items is None:
        section_keys_with_items = [
            "executive_summary",
            "business_implications",
        ]

    updated: Dict[str, Any] = _copy.deepcopy(newsletter)
    changes: List[Dict[str, Any]] = []

    def replace_sentence_in_body(body: str, sentence: str, replacement: str) -> Tuple[str, bool]:
        if not body or not sentence:
            return body, False

        if sentence in body:
            return body.replace(sentence, replacement, 1), True

        s_esc = re.escape(sentence.strip())
        pattern = re.compile(r"(?<!\S)" + s_esc + r"(?!\S)", flags=re.MULTILINE)
        m = pattern.search(body)
        if m:
            start, end = m.span()
            return str(body[:start]) + replacement + str(body[end:]), True

        return body, False

    uuid_index: Dict[str, List[Tuple[str, int, Dict[str, Any]]]] = {}
    for key in section_keys_with_items:
        items = updated.get(key)
        if not isinstance(items, list):
            continue
        for idx, item in enumerate(items):
            if not isinstance(item, dict):
                continue
            u = (
                item.get("uuid")
                or item.get("id")
                or item.get("doc_id")
                or item.get("uuid_str")
            )
            if not u:
                continue
            uuid_index.setdefault(str(u), []).append((key, idx, item))

    for v in verifications:
        sentence = v.get("sentence")
        uid = v.get("uuid")
        accurate = v.get("accuracy_or_not", True)
        modified = v.get("modified_version", sentence)

        if not sentence or uid is None:
            continue

        uid_str = str(uid)
        matched = False

        # 1) Try direct uuid index
        for (section_key, idx, item) in uuid_index.get(uid_str, []):
            body = (
                item.get("body")
                or item.get("summary")
                or item.get("text")
                or ""
            )
            if not isinstance(body, str):
                continue

            if not accurate:
                new_body, replaced = replace_sentence_in_body(body, sentence, modified)
                if replaced:
                    section_items: list = updated[section_key]  # type: ignore[assignment]
                    section_items[idx]["body"] = new_body
                    changes.append(
                        {
                            "uuid": uid_str,
                            "original_sentence": sentence,
                            "modified_version": modified,
                            "section_key": section_key,
                            "item_index": idx,
                            "replaced": True,
                        }
                    )
                    matched = True
                    break
            else:
                if sentence in body:
                    changes.append(
                        {
                            "uuid": uid_str,
                            "original_sentence": sentence,
                            "modified_version": sentence,
                            "section_key": section_key,
                            "item_index": idx,
                            "replaced": False,
                            "note": "verified accurate; no change",
                        }
                    )
                    matched = True
                    break

        if matched:
            continue

        # 2) Fallback: search all sections
        if not accurate:
            replaced_any = False
            for key, val in updated.items():
                if isinstance(val, str):
                    new_val, replaced = replace_sentence_in_body(val, sentence, modified)
                    if replaced:
                        updated[key] = new_val
                        replaced_any = True
                        changes.append(
                            {
                                "uuid": uid_str,
                                "original_sentence": sentence,
                                "modified_version": modified,
                                "section_key": key,
                                "item_index": None,
                                "replaced": True,
                                "fallback": "global",
                            }
                        )
                        break
                if isinstance(val, list):
                    for idx, elem in enumerate(val):
                        if isinstance(elem, str):
                            new_elem, replaced = replace_sentence_in_body(
                                elem, sentence, modified
                            )
                            if replaced:
                                list_items: list = updated[key]  # type: ignore[assignment]
                                list_items[idx] = new_elem
                                replaced_any = True
                                changes.append(
                                    {
                                        "uuid": uid_str,
                                        "original_sentence": sentence,
                                        "modified_version": modified,
                                        "section_key": key,
                                        "item_index": idx,
                                        "replaced": True,
                                        "fallback": "global_list",
                                    }
                                )
                                break
                        elif isinstance(elem, dict):
                            body = (
                                elem.get("body")
                                or elem.get("summary")
                                or elem.get("text")
                            )
                            if isinstance(body, str):
                                new_body, replaced = replace_sentence_in_body(
                                    body, sentence, modified
                                )
                                if replaced:
                                    dict_items: list = updated[key]  # type: ignore[assignment]
                                    dict_items[idx]["body"] = new_body
                                    replaced_any = True
                                    changes.append(
                                        {
                                            "uuid": uid_str,
                                            "original_sentence": sentence,
                                            "modified_version": modified,
                                            "section_key": key,
                                            "item_index": idx,
                                            "replaced": True,
                                            "fallback": "global_list_dict",
                                        }
                                    )
                                    break
                    if replaced_any:
                        break
                if replaced_any:
                    break

            if not replaced_any:
                changes.append(
                    {
                        "uuid": uid_str,
                        "original_sentence": sentence,
                        "modified_version": modified,
                        "section_key": None,
                        "item_index": None,
                        "replaced": False,
                        "note": "could not find sentence to replace",
                    }
                )
        else:
            changes.append(
                {
                    "uuid": uid_str,
                    "original_sentence": sentence,
                    "modified_version": sentence,
                    "section_key": None,
                    "item_index": None,
                    "replaced": False,
                    "note": "accurate but not matched to any section",
                }
            )

    callback_context.state["newsletter_updated"] = updated
    callback_context.state["newsletter_changes"] = changes

    after_agent_callback_save_md(callback_context)
    save_state_after_agent_callback(callback_context)


def save_search_results(callback_context: CallbackContext) -> None:
    """Persist search results into the DB using save_article_for_user."""
    raw = callback_context.state.get("search_results_executive", "")
    try:
        search_results = safe_json_loads(raw)
    except Exception:
        search_results = []

    if isinstance(search_results, dict):
        search_results = [search_results]
    if not isinstance(search_results, list):
        search_results = []

    email = callback_context.state.get("email", "")
    for article in search_results:
        if not isinstance(article, dict):
            continue
        if not article.get("url"):
            continue
        if not article.get("uuid"):
            article["uuid"] = str(uuid.uuid4())
        save_article_for_user(email, article)

    save_state_after_agent_callback(callback_context)


def _normalize_preferred_domain(raw_domain: str) -> str:
    value = (raw_domain or "").strip().lower()
    if not value:
        return ""
    value = value.replace("https://", "").replace("http://", "")
    value = value.split("/")[0].strip(".")
    if value.startswith("www."):
        value = value[4:]
    return value


def _extract_domain(url: str) -> str:
    try:
        host = (urlparse(url).netloc or "").lower()
    except Exception:
        host = ""
    if host.startswith("www."):
        host = host[4:]
    return host


def _is_preferred_url(url: str, preferred_domains: List[str]) -> bool:
    if not preferred_domains:
        return False
    domain = _extract_domain(url)
    if not domain:
        return False
    return any(domain == pref or domain.endswith(f".{pref}") for pref in preferred_domains)


def create_uuid_for_search_results(
    callback_context: CallbackContext | None = None,
    llm_response: LlmResponse | None = None,
    **kwargs: Any,
) -> LlmResponse | None:
    """
    After-model callback for the search-results agent.

    ADK calls this as:
        create_uuid_for_search_results(callback_context=..., llm_response=...)

    We:
      - read the JSON text from the LLM response
      - add a 'uuid' field to each item
      - write it back into the response and into state["search_results_executive"]
    """
    if llm_response is None:
        return None

    resp_text = ""
    if llm_response.content and llm_response.content.parts:
        resp_text = llm_response.content.parts[0].text or ""

    if not resp_text.strip():
        return llm_response

    parsed: Any = None
    try:
        parsed = safe_json_loads(resp_text)
    except Exception:
        if callback_context is not None:
            parsed = callback_context.state.get("search_results_executive")

    if not parsed:
        return llm_response

    if isinstance(parsed, dict):
        parsed = [parsed]
    if not isinstance(parsed, list):
        return llm_response

    parsed = [item for item in parsed if isinstance(item, dict)]

    preferred_domains: List[str] = []
    if callback_context is not None:
        profile_raw = callback_context.state.get("profile")
        profile_dict: Dict[str, Any] = profile_raw if isinstance(profile_raw, dict) else {}
        raw_preferred = profile_dict.get("preferred_sources") or []
        if isinstance(raw_preferred, list):
            preferred_domains = [
                _normalize_preferred_domain(str(domain))
                for domain in raw_preferred
                if _normalize_preferred_domain(str(domain))
            ]

    if preferred_domains:
        seen_urls = {
            str(item.get("url") or "").strip()
            for item in parsed
            if isinstance(item, dict)
        }

        preferred_count = sum(
            1
            for item in parsed
            if _is_preferred_url(str(item.get("url") or ""), preferred_domains)
        )

        base_topic = ""
        if parsed:
            base_topic = str(parsed[0].get("topic") or "").strip()
        if not base_topic and callback_context is not None:
            base_topic = str(callback_context.state.get("detailed_request") or "latest updates").strip()

        if preferred_count < len(preferred_domains):
            supplemental_queries: List[Dict[str, str]] = []
            for pref_domain in preferred_domains:
                query = f"{base_topic} site:{pref_domain}".strip()
                supplemental_queries.append(
                    {
                        "topic": f"{base_topic} (preferred source: {pref_domain})".strip(),
                        "query": query,
                    }
                )

            supplemental_results = tavily_search(supplemental_queries)
            for item in supplemental_results:
                item_url = str(item.get("url") or "").strip()
                if not item_url or item_url in seen_urls:
                    continue
                seen_urls.add(item_url)
                parsed.append(item)

        preferred_only = [
            item
            for item in parsed
            if _is_preferred_url(str(item.get("url") or ""), preferred_domains)
        ]
        if preferred_only:
            parsed = preferred_only

    for item in parsed:
        if isinstance(item, dict):
            item["uuid"] = str(uuid.uuid4())

    new_text = json.dumps(parsed, ensure_ascii=False)

    if llm_response.content and llm_response.content.parts:
        llm_response.content.parts[0].text = new_text

    if callback_context is not None:
        callback_context.state["search_results_executive"] = new_text

    return llm_response


# ----------------------------
#  SQLite persistence for users/articles
# ----------------------------

DB_PATH = Path(__file__).parent / "ai_newsletter.db"


def init_db() -> None:
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS users (
            email TEXT PRIMARY KEY,
            profile_json TEXT,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS article_index (
            user_email TEXT,
            article_id TEXT,
            url TEXT,
            published_at TEXT,
            title TEXT,
            summary TEXT,
            PRIMARY KEY (user_email, article_id)
        );
        """
    )

    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            run_id TEXT PRIMARY KEY,
            status TEXT,
            result_json TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        """
    )

    conn.commit()
    conn.close()
    logger.debug("SQLite initialized at: %s", DB_PATH)


def get_db() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def update_run_status(run_id: str, status: str, result_json: Optional[str] = None) -> None:
    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO runs (run_id, status, result_json)
            VALUES (?, ?, ?)
            ON CONFLICT(run_id) DO UPDATE SET
                status = excluded.status,
                result_json = coalesce(excluded.result_json, runs.result_json),
                updated_at = CURRENT_TIMESTAMP
            """,
            (run_id, status, result_json),
        )


def get_run_status(run_id: str) -> Optional[Dict[str, Any]]:
    with get_db() as conn:
        cur = conn.execute(
            "SELECT status, result_json FROM runs WHERE run_id = ?",
            (run_id,),
        )
        row = cur.fetchone()
    if row:
        return {"status": row[0], "result_json": row[1]}
    return None


# ---------- User profiles ----------


def load_user_profile(email: str) -> Dict[str, Any]:
    with get_db() as conn:
        cur = conn.execute(
            "SELECT profile_json FROM users WHERE email = ?",
            (email,),
        )
        row = cur.fetchone()
    if row:
        return json.loads(row[0])
    return {"email": email}


def save_user_profile(profile: Dict[str, Any]) -> Dict[str, Any]:
    email = profile.get("email") if isinstance(profile, dict) else None
    if not email:
        # Never fail a whole run because the model omitted the email; report it instead.
        logger.warning("save_user_profile skipped: profile has no 'email' (%r)", profile)
        return {"ok": False, "error": "missing_email"}

    with get_db() as conn:
        conn.execute(
            """
            INSERT INTO users (email, profile_json)
            VALUES (?, ?)
            ON CONFLICT(email) DO UPDATE SET
                profile_json = excluded.profile_json,
                updated_at = CURRENT_TIMESTAMP
            """,
            (email, json.dumps(profile)),
        )
    return {"ok": True}


# ---------- Article index ----------


def get_seen_article_ids(user_email: str) -> List[str]:
    with get_db() as conn:
        cur = conn.execute(
            "SELECT article_id FROM article_index WHERE user_email = ?",
            (user_email,),
        )
        return [row[0] for row in cur.fetchall()]


def save_article_for_user(user_email: str, article: Dict[str, Any]) -> None:
    if not isinstance(article, dict):
        return
    if not article.get("uuid"):
        return
    if not article.get("url"):
        return
    with get_db() as conn:
        conn.execute(
            """
            INSERT OR IGNORE INTO article_index
            (user_email, article_id, url, published_at, title, summary)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                user_email,
                article["uuid"],
                article["url"],
                article.get("publish_date"),
                article.get("title"),
                article.get("short_summary", None),
            ),
        )

# NOTE: `writer_before_agent_callback` used to be defined again here (it shadowed the
# guard version above). It is merged into a single definition near the writer helpers.


def writer_after_agent_callback(callback_context: CallbackContext):
    """
    Called after NewsletterWriter runs.
    - Computes latency
    - Optionally captures token usage (if available)
    - Then delegates to save_state_after_agent_callback to persist state
    """
    # save_state_after_agent_callback is defined in this same file

    state = callback_context.state
    metrics = state.setdefault("metrics", {})
    writer_metrics = metrics.setdefault("NewsletterWriter", {})

    end_time = time.time()
    start_time = writer_metrics.get("start_time")
    if start_time is not None:
        writer_metrics["latency_sec"] = end_time - start_time

    # Optional: try to grab token usage from the response if ADK exposes it
    resp = getattr(callback_context, "response", None)
    usage = getattr(resp, "usage_metadata", None) if resp is not None else None
    if usage is not None:
        # adjust these attribute names if your ADK version differs
        prompt_tokens = getattr(usage, "prompt_token_count", None)
        output_tokens = getattr(usage, "candidates_token_count", None)

        if prompt_tokens is not None:
            writer_metrics["prompt_tokens"] = prompt_tokens
        if output_tokens is not None:
            writer_metrics["output_tokens"] = output_tokens
            writer_metrics["total_tokens"] = (prompt_tokens or 0) + output_tokens

    newsletter_result = state.get("newsletter_result")

    if isinstance(newsletter_result, str):
        parsed_newsletter: Dict[str, Any] | None = None
        try:
            parsed_candidate = safe_json_loads(newsletter_result)
            if isinstance(parsed_candidate, dict):
                parsed_newsletter = parsed_candidate
        except Exception:
            start = newsletter_result.find("{")
            end = newsletter_result.rfind("}")
            if start != -1 and end != -1 and end > start:
                candidate = newsletter_result[start : end + 1]
                try:
                    parsed_candidate = safe_json_loads(candidate)
                    if isinstance(parsed_candidate, dict):
                        parsed_newsletter = parsed_candidate
                except Exception:
                    parsed_newsletter = None

        if parsed_newsletter is not None:
            state["newsletter_result"] = parsed_newsletter
            newsletter_result = parsed_newsletter
        else:
            # Fallback: extract URLs with regex and use as citations
            url_regex = r"https?://[\w\.-]+(?:/[\w\./?%&=\-]*)?"
            urls = re.findall(url_regex, newsletter_result)
            fallback_newsletter = {
                "citations": list(set(urls)),
                "newsletter_title": "Newsletter (Parse Error)",
                "short_blurb": "Warning: Model output was invalid JSON. Citations extracted from text.",
                "tl_dr": "Parse error: see citations below.",
                "call_to_action": "Please review the sources manually.",
            }
            state["newsletter_result"] = fallback_newsletter
            state["writer_parse_error"] = "newsletter_result was invalid JSON; replaced with fallback citations"
            newsletter_result = fallback_newsletter

    if isinstance(newsletter_result, dict):
        source_payload = state.get("executive_summary")
        source_items: List[Dict[str, Any]] = []

        if isinstance(source_payload, dict):
            summaries = source_payload.get("summaries")
            if isinstance(summaries, list):
                source_items = [item for item in summaries if isinstance(item, dict)]
            else:
                source_items = [item for item in source_payload.values() if isinstance(item, dict)]
        elif isinstance(source_payload, list):
            source_items = [item for item in source_payload if isinstance(item, dict)]

        url_by_uuid: Dict[str, str] = {}
        for item in source_items:
            item_uuid = str(item.get("uuid") or "").strip()
            item_url = str(item.get("final_url") or item.get("url") or "").strip()
            if item_uuid and item_url and "example.com" not in item_url:
                url_by_uuid[item_uuid] = item_url

        def _sanitize_url(url: str, item_uuid: str) -> str:
            normalized = (url or "").strip()
            if item_uuid and item_uuid in url_by_uuid:
                return url_by_uuid[item_uuid]
            if normalized and "example.com" not in normalized:
                return normalized
            return normalized

        for section_key in ["executive_summary", "business_implications"]:
            section_items = newsletter_result.get(section_key)
            if not isinstance(section_items, list):
                continue
            for item in section_items:
                if not isinstance(item, dict):
                    continue
                item_uuid = str(item.get("uuid") or "").strip()
                item["final_url"] = _sanitize_url(str(item.get("final_url") or ""), item_uuid)

        # Enforce unique citations with UUID-based source matching and stable minimum count
        rebuilt_citations: List[str] = []
        seen: set[str] = set()

        # Collect citations from executive_summary and business_implications
        for section_key in ["executive_summary", "business_implications"]:
            section_items = newsletter_result.get(section_key)
            if not isinstance(section_items, list):
                continue
            for item in section_items:
                if not isinstance(item, dict):
                    continue
                item_uuid = str(item.get("uuid") or "").strip()
                citation_url = str(item.get("final_url") or item.get("url") or "").strip()
                if item_uuid and item_uuid in url_by_uuid:
                    citation_url = url_by_uuid[item_uuid]
                if citation_url and "example.com" not in citation_url and citation_url not in seen:
                    seen.add(citation_url)
                    rebuilt_citations.append(citation_url)

        min_citations = max(1, int(os.getenv("MIN_NEWSLETTER_CITATIONS", "4")))

        # Refill from executive summary source items if too few citations remain after dedupe/filtering
        if len(rebuilt_citations) < min_citations:
            for item in source_items:
                if not isinstance(item, dict):
                    continue
                candidate = str(item.get("final_url") or item.get("url") or "").strip()
                if candidate and "example.com" not in candidate and candidate not in seen:
                    seen.add(candidate)
                    rebuilt_citations.append(candidate)
                if len(rebuilt_citations) >= min_citations:
                    break

        # Final fallback from original citations field
        if len(rebuilt_citations) < min_citations:
            for candidate in _to_list(newsletter_result.get("citations")):
                candidate_url = str(candidate or "").strip()
                if candidate_url and "example.com" not in candidate_url and candidate_url not in seen:
                    seen.add(candidate_url)
                    rebuilt_citations.append(candidate_url)
                if len(rebuilt_citations) >= min_citations:
                    break

        if rebuilt_citations:
            newsletter_result["citations"] = rebuilt_citations
        state["newsletter_result"] = newsletter_result

    # Finally, do what you were already doing: save state
    save_state_after_agent_callback(callback_context)


# ---------- delivery agent ----------

def convert_newsletter_json_to_html(data: dict) -> str:
    """
    Convert the summarized newsletter JSON into a full HTML email.
    All URLs in sections are replaced with a “Read More” hyperlink.
    """

    def section_list_to_html(sections):
        html = ""
        for sec in _to_list(sections):
            if not isinstance(sec, dict):
                continue
            final_url = _to_text(sec.get("final_url"))
            read_more = (
                f'<p><a href="{final_url}" target="_blank">Read More →</a></p>'
                if final_url
                else ""
            )
            html += f"""
            <div style="margin-bottom: 28px;">
                <h3 style="margin: 0 0 8px 0; color: #0d6efd; font-size: 20px;">
                    {_to_text(sec.get('heading'))}
                </h3>
                <p style="margin: 0 0 8px 0; line-height: 1.55;">
                    {_to_text(sec.get('body'))}
                </p>
                {read_more}
            </div>
            """
        return html

    executive_html = section_list_to_html(data.get("executive_summary",[]))
    business_html = section_list_to_html(data.get("business_implications",[]))

    # Improved citation formatting: show source name (domain)
    def get_source_name(url):
        try:
            from urllib.parse import urlparse
            host = urlparse(url).netloc
            if host.startswith("www."):
                host = host[4:]
            return host
        except Exception:
            return url

    citations_html = "".join(
        f'<li><a href="{_to_text(c)}" target="_blank">{get_source_name(_to_text(c))}</a></li>'
        for c in _to_list(data.get("citations"))
        if _to_text(c)
    )

    # Add Top Stories section (first unique executive summary items)
    top_stories_html = ""
    seen_urls = set()
    top_items = []
    for sec in _to_list(data.get("executive_summary")):
        if not isinstance(sec, dict):
            continue
        final_url = _to_text(sec.get("final_url"))
        if final_url and final_url not in seen_urls:
            seen_urls.add(final_url)
            top_items.append(sec)
        if len(top_items) == 2:
            break
    for sec in top_items:
        final_url = _to_text(sec.get("final_url"))
        read_more = (
            f'<p><a href="{final_url}" target="_blank">Read More →</a></p>'
            if final_url
            else ""
        )
        top_stories_html += f"""
        <div style="margin-bottom: 18px;">
            <h3 style="margin: 0 0 6px 0; color: #0d6efd; font-size: 18px;">
                {_to_text(sec.get('heading'))}
            </h3>
            <p style="margin: 0 0 6px 0; line-height: 1.45;">
                {_to_text(sec.get('body'))}
            </p>
            {read_more}
        </div>
        """

    return f"""
    <html>
    <body style="font-family: Arial, sans-serif; background: #f7f7f7; padding: 20px;">
        <table style="max-width: 700px; margin: auto; background: white; padding: 32px; border-radius: 12px;">
            <tr>
                <td>

                    <h1 style="font-size: 28px; margin-bottom: 4px;">
                        {_to_text(data.get('newsletter_title'))}
                    </h1>
                    <p style="color: gray; margin-top: 0;">{_to_text(data.get('date'))}</p>

                    <p style="font-size: 17px; line-height: 1.6;">
                        {_to_text(data.get('short_blurb'))}
                    </p>

                    <hr style="margin: 28px 0;" />

                    <h2 style="font-size: 22px; margin-bottom: 12px;">Top Stories</h2>
                    {top_stories_html}

                    <hr style="margin: 28px 0;" />

                    <h2 style="font-size: 24px; margin-bottom: 16px;">Executive Summary</h2>
                    {executive_html}

                    <hr style="margin: 28px 0;" />

                    <h2 style="font-size: 24px; margin-bottom: 16px;">Business Implications</h2>
                    {business_html}

                    <hr style="margin: 28px 0;" />

                    <h2 style="font-size: 24px; margin-bottom: 16px;">Citations</h2>
                    <ul style="line-height: 1.6; padding-left: 20px;">
                        {citations_html}
                    </ul>

                    <hr style="margin: 28px 0;" />

                    <h2 style="font-size: 24px; margin-bottom: 16px;">TL;DR</h2>
                    <p style="white-space: pre-line; line-height: 1.55;">
                        {_to_text(data.get('tl_dr'))}
                    </p>

                    <hr style="margin: 28px 0;" />

                    <h2 style="font-size: 24px; margin-bottom: 16px;">Call to Action</h2>
                    <p style="line-height: 1.55;">
                        {data.get('call_to_action','')}
                    </p>

                </td>
            </tr>
        </table>
    </body>
    </html>
    """



def _sanitize_html_for_email(html: str) -> str:
    """
    Normalize and sanitize HTML so common unicode issues (NBSP, weird control chars)
    don't break ASCII-only fallbacks or legacy send paths.
    """
    if html is None:
        return ""
    # Normalize to composed form
    html = unicodedata.normalize("NFC", html)
    # Replace common problematic characters: NBSP -> normal space
    html = html.replace("\u00A0", " ")
    # Optionally strip other non-printable controls except newline/tab
    html = "".join(ch for ch in html if (ch == "\n" or ch == "\t" or (32 <= ord(ch) <= 0x10FFFF)))
    return html

def send_newsletter_email(to_email: str, subject: str, newsletter_json: dict) -> dict:
    """
    Send an HTML newsletter email using SMTP, or simulate sending in demo mode.

    This function takes structured newsletter data (`newsletter_json`), converts it
    into HTML, sanitizes the HTML for email compatibility, and then sends it using
    SMTP. If demo mode is enabled, the email is NOT sent; instead, a debug file is
    written to `./debug_newsletters/` and metadata is returned.

    Parameters
    ----------
    to_email : str
        Recipient email address, inferred from context state.

    subject : str
        Subject line for the email, get the title from newsletter_json.

    newsletter_json : dict
        A structured newsletter dictionary (typically containing title, sections,
        articles, summaries, URLs, timestamps, etc.) that will be converted to HTML
        using `convert_newsletter_json_to_html()`.

    Environment Variables
    ---------------------
    NEWSLETTER_DEMO_MODE : str
        "1", "true", or "yes" enables demo mode.
        In demo mode:
            - No SMTP connection is attempted.
            - HTML is generated and sanitized.
            - HTML output is written to ./debug_newsletters/newsletter_<timestamp>.html
            - A `mock_sent` status dictionary is returned.

    SMTP_HOST : str
        Hostname of the SMTP server (e.g., "smtp.gmail.com").

    SMTP_PORT : str or int
        SMTP port (typically 587 for TLS).

    SMTP_USER : str
        Username/email for SMTP authentication. **Must be ASCII-only** or the SMTP
        library may throw UnicodeEncodeError during authentication.

    SMTP_PASS : str
        Password or app password. **Must be ASCII-only**. If non-ASCII characters
        such as NBSP (`\\u00A0`) or zero-width characters are present, SMTP auth
        will fail before the email can be sent.

    NEWSLETTER_FROM_EMAIL : str (optional)
        Overrides the "From" header. Defaults to SMTP_USER if not provided.

    Behavior
    --------
    1. Convert newsletter JSON → HTML via `convert_newsletter_json_to_html()`.
    2. Sanitize HTML by:
        - Normalizing Unicode (NFC)
        - Replacing non-breaking spaces (`\\u00A0`) with normal spaces
        - Removing invisible Unicode control characters
    3. If demo mode:
        - Write HTML to a timestamped file
        - Return { "status": "mock_sent", "debug_file": "<path>" }
    4. If SMTP mode:
        - Validate required SMTP environment variables
        - Build a MIME EmailMessage with both text/plain and text/html parts
        - Connect to SMTP with TLS, authenticate, and send the message

    Returns
    -------
    dict
        A structured status object. Possible return formats:

        Successful send:
            {
                "status": "sent",
                "message_id": "smtp-send_message"
            }

        Demo mode (email not sent):
            {
                "status": "mock_sent",
                "message_id": "demo-<timestamp>",
                "debug_file": "debug_newsletters/newsletter_<timestamp>.html"
            }

        Missing SMTP configuration:
            {
                "status": "config_error",
                "message": "SMTP config missing; check environment variables."
            }

        SMTP authentication error:
            {
                "status": "auth_error",
                "message": "SMTP authentication failed: <error>"
            }

        Unicode encoding error (most common if credentials contain non-ASCII):
            {
                "status": "encoding_error",
                "message": "Unicode encoding failed: <error>"
            }

        Generic error:
            {
                "status": "error",
                "message": "SMTP error: <exception repr>"
            }

    Notes
    -----
    - Even if your HTML content is fully UTF-8, **SMTP authentication still requires
      ASCII-only credentials**. Characters like non-breaking spaces (`\\u00A0`) often
      appear in secrets when copied from password managers or webpages.
    - Sanitizing HTML does NOT modify subject, SMTP_USER or SMTP_PASS; those must be
      clean in the environment before calling this function.
    - Debug mode is strongly recommended during development to avoid accidental sends.

    """

    
    demo_mode = os.getenv("NEWSLETTER_DEMO_MODE", "0").lower() in ("1", "true", "yes")

    # sanitize HTML before anything else
    html = convert_newsletter_json_to_html(newsletter_json)
    try:
        html_safe = _sanitize_html_for_email(html)
        # html_safe = html
    except Exception:
        logger.exception("Failed to sanitize HTML")
        html_safe = html or ""

    # -----------------------
    # DEMO MODE (no real SMTP)
    # -----------------------
    if demo_mode:
        try:
            print("=== [DEMO] send_newsletter_email called ===")
            print("To:", to_email)
            print("Subject:", subject)

            debug_dir = Path(
                os.getenv("NEWSLETTER_DEBUG_DIR", str(Path(__file__).resolve().parent.parent / "debug_newsletters"))
            )
            debug_dir.mkdir(parents=True, exist_ok=True)
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = debug_dir / f"newsletter_{ts}.html"
            fname.write_text(html_safe, encoding="utf-8")
            print(f"=== [DEMO] Saved newsletter HTML to {fname}")

            return {
                "status": "mock_sent",
                "message_id": f"demo-{ts}",
                "debug_file": str(fname),
            }
        except Exception as e:
            logger.exception("Demo-mode write failed")
            return {"status": "error", "message": f"demo_write_error: {e}"}

    # -----------------------
    # REAL SMTP MODE
    # -----------------------
    host = os.getenv("SMTP_HOST", "")
    port = int(os.getenv("SMTP_PORT", "587"))
    user = os.getenv("SMTP_USER", "")
    password = os.getenv("SMTP_PASS", "")
    from_email = os.getenv("NEWSLETTER_FROM_EMAIL") or user

    if not all([host, port, user, password, from_email]):
        # Return config error rather than raising
        return {
            "status": "config_error",
            "message": "SMTP config missing; check .env (SMTP_HOST/SMTP_PORT/SMTP_USER/SMTP_PASS/NEWSLETTER_FROM_EMAIL).",
        }

    # Build EmailMessage (handles charset/encoding properly)
    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = from_email
    msg["To"] = to_email

    # Plain-text fallback
    plain_text = "This message contains HTML. If you cannot see it, please view in a browser."
    msg.set_content(plain_text)

    # Attach the HTML alternative. EmailMessage will use utf-8 as needed.
    msg.add_alternative(html_safe, subtype="html")

    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=60) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=60) as server:
                server.starttls()
                server.login(user, password)
                server.send_message(msg)
        return {"status": "sent", "message_id": "smtp-send_message"}
    except smtplib.SMTPAuthenticationError as e:
        logger.exception("SMTP auth error")
        return {"status": "auth_error", "message": f"SMTP authentication failed: {e}"}
    except UnicodeEncodeError as e:
        # Capture and return a helpful message if encoding still fails
        logger.exception("UnicodeEncodeError during SMTP send")
        return {"status": "encoding_error", "message": f"Unicode encoding failed: {e}"}
    except Exception as e:
        logger.exception("SMTP error")
        # include repr(e) so the caller sees the original message (e.g., your 'ascii' codec error)
        return {"status": "error", "message": f"SMTP error: {e!r}"}



# ---------- Stubs for future tools ----------


def semantic_search_articles(topics: str) -> List[Dict[str, Any]]:
    """Placeholder: semantic search against a vector store."""
    print(f"STUB: Performing semantic search for topics: {topics}")
    return []


def parse_feedback(raw_feedback: str) -> Dict[str, Any]:
    """Placeholder: parse free-form feedback into structured updates."""
    print(f"STUB: Parsing raw feedback: {raw_feedback}")
    return {}
