"""One-shot CLI runner for the newsletter pipeline (no web UI required).

Examples:
    uv run genl-run --email me@example.com --request "AI agents in enterprise, last 14 days"
    uv run genl-run --request "LLM safety" --send        # actually send the email
    uv run python -m ai_newsletter.cli --demo --trace
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from .logger_config import set_console_level
from .runner import build_initial_state, run_pipeline
from .utility import convert_newsletter_json_to_html

logger = logging.getLogger("ai_newsletter.cli")


def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="genl-run",
        description="Run the AI newsletter pipeline once and write the newsletter to disk.",
    )
    parser.add_argument(
        "--email",
        default=os.getenv("NEWSLETTER_TO_EMAIL", "demo@example.com"),
        help="Recipient email (default: $NEWSLETTER_TO_EMAIL or demo@example.com)",
    )
    parser.add_argument(
        "--request",
        default=os.getenv("NEWSLETTER_REQUEST", "Latest AI research and business news from the past 14 days."),
        help="Detailed newsletter request passed to the planner.",
    )
    parser.add_argument("--date", default=None, help="Publication date (YYYY-MM-DD). Defaults to today.")
    parser.add_argument(
        "--technical-level",
        default=os.getenv("NEWSLETTER_TECHNICAL_LEVEL", "intermediate"),
        choices=["beginner", "intermediate", "expert"],
    )
    parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        default=None,
        help="Preferred source domain (repeatable), e.g. --source openai.com",
    )
    parser.add_argument(
        "--send",
        action="store_true",
        help="Send the email (disables NEWSLETTER_DEMO_MODE). Without it, HTML is written to disk instead.",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="Where to write the .md/.html artifacts (default: <repo>/newsletters)",
    )
    parser.add_argument("--json", action="store_true", help="Print the run result as JSON.")
    parser.add_argument("--trace", action="store_true", help="Print agent/tool events while running.")
    parser.add_argument("--quiet", action="store_true", help="Only print the final artifact paths.")
    return parser.parse_args(argv)


def _summarize(state: Dict[str, Any]) -> Dict[str, Any]:
    newsletter = state.get("newsletter_updated") or state.get("newsletter_result") or {}
    if not isinstance(newsletter, dict):
        newsletter = {}
    return {
        "title": newsletter.get("newsletter_title"),
        "date": newsletter.get("date"),
        "executive_summary_items": len(newsletter.get("executive_summary") or []),
        "business_implications_items": len(newsletter.get("business_implications") or []),
        "citations": len(newsletter.get("citations") or []),
        "dispatch": state.get("dispatch_result") or state.get("delivery_result"),
    }


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)

    set_console_level(logging.ERROR if args.quiet else logging.INFO)

    # Demo mode is the safe default: no SMTP traffic unless --send is explicit.
    if args.send:
        os.environ["NEWSLETTER_DEMO_MODE"] = "0"
    else:
        os.environ.setdefault("NEWSLETTER_DEMO_MODE", "1")

    out_dir = Path(args.out_dir or os.getenv("NEWSLETTER_OUTPUT_DIR") or Path.cwd() / "newsletters")
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = args.sources if args.sources is not None else [s for s in os.getenv("NEWSLETTER_SOURCES", "").split(",") if s]
    state = build_initial_state(
        email=args.email,
        detailed_request=args.request,
        current_date=args.date or datetime.utcnow().date().isoformat(),
        profile={
            "technical_level": args.technical_level,
            "preferred_sources": sources,
        },
    )

    def on_event(event: Any) -> None:
        if args.quiet or not args.trace:
            return
        agent = getattr(event, "agent_name", "agent")
        parts = getattr(getattr(event, "content", None), "parts", None) or []
        for part in parts:
            call = getattr(part, "function_call", None)
            if call is not None:
                print(f"  → {agent}.{getattr(call, 'name', 'tool')}()")

    print(f"Running pipeline for {args.email} | model={os.environ.get('DEFAULT_MODEL', 'mistral/mistral-small-latest')}")
    try:
        result = asyncio.run(run_pipeline(state, on_event=on_event))
    except RuntimeError as exc:  # guard rails (e.g. "not a newsletter request")
        print(f"Aborted: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # surface a clean failure instead of a traceback dump
        logger.error("Pipeline failed: %s", exc, exc_info=logger.isEnabledFor(logging.DEBUG))
        return 1

    md = result.get("newsletter_md") or ""
    stamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    md_path = out_dir / f"newsletter_{stamp}.md"
    if md:
        md_path.write_text(md, encoding="utf-8")

    newsletter = result["state"].get("newsletter_updated") or result["state"].get("newsletter_result")
    html_path = None
    if isinstance(newsletter, dict) and newsletter:
        html_path = out_dir / f"newsletter_{stamp}.html"
        html_path.write_text(convert_newsletter_json_to_html(newsletter), encoding="utf-8")

    summary = _summarize(result["state"])
    summary.update(
        {
            "run_id": result["run_id"],
            "status": "completed" if md else "empty",
            "markdown_path": str(md_path) if md else None,
            "html_path": str(html_path) if html_path else None,
            "demo_mode": os.environ.get("NEWSLETTER_DEMO_MODE", "1") != "0",
        }
    )

    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    elif args.quiet:
        if md_path.exists():
            print(md_path)
    else:
        print("\nRun complete")
        print(f"  run_id   : {summary['run_id']}")
        print(f"  title    : {summary['title']}")
        print(f"  sections : {summary['executive_summary_items']} exec / {summary['business_implications_items']} business")
        print(f"  citations: {summary['citations']}")
        print(f"  markdown : {md_path if md else '(none generated)'}")
        print(f"  html     : {html_path or '-'}")
        print(f"  demo mode: {summary['demo_mode']}")

    if not md:
        if result.get("final_response_text"):
            print(result["final_response_text"], file=sys.stderr)
        print("No newsletter markdown produced — check logs/ai_newsletter_runtime.log", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
