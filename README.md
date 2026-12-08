# genl-ai — AI Newsletter multi-agent pipeline (Google ADK)

Sequential ADK pipeline that plans topics, searches the web (Tavily), fetches and
summarizes articles, writes a newsletter, fact-checks it against the sources, and
optionally emails it.

No web UI required — the pipeline runs from a CLI, an HTTP bridge, or a file-inbox worker.

```
planning_pipeline        profile → historical recommender → planner
summary_pipeline         tavily search → page fetch → summarizer
writer + verifier        NewsletterWriter → NewsletterVerifier (repairs inaccuracies)
dispatcher               JSON → HTML email (SMTP or demo file)
feedback_agent           turns free-text feedback into profile updates
```

## Quick start (test in ~5 minutes)

**0. Install `uv`** (one time): https://docs.astral.sh/uv/getting-started/installation/
No Python needed beforehand — `uv` downloads Python 3.13 for you.

**1. Install dependencies** (from the repo root):

```bash
uv sync
```

**2. Activate the virtualenv** (only needed if you run `adk`/`python` directly):

```bash
# macOS / Linux
source .venv/bin/activate

# Windows (cmd)
.venv\Scripts\activate
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
```

**3. Create `.env` and fill in the keys:**

```bash
cp .env.example .env        # macOS / Linux
copy .env.example .env      # Windows
```

Minimum required values in `.env`:

```ini
# --- LLM (Google AI Studio key: https://aistudio.google.com/apikey) ---
DEFAULT_MODEL=gemini/gemini-2.5-flash
GOOGLE_API_KEY=AIza...your-key

# --- Web search (free key: https://tavily.com) ---
TAVILY_API_KEY=tvly-...your-key

# --- Email delivery via Gmail app password ---
# https://myaccount.google.com/apppasswords  (needs 2-Step Verification on)
SMTP_HOST=smtp.gmail.com
SMTP_PORT=587
SMTP_USER=you@gmail.com          # sender account
SMTP_PASS=abcd efgh ijkl mnop    # 16-char app password, NOT your login password
NEWSLETTER_FROM_EMAIL=you@gmail.com
NEWSLETTER_TO_EMAIL=you@gmail.com   # default recipient when none is given
NEWSLETTER_DEMO_MODE=0           # 1 = don't send, just write HTML to debug_newsletters/
```

Leave `NEWSLETTER_DEMO_MODE=1` if you only want to inspect the output without emailing anyone.

**4. Run the ADK dev UI** (from the repo root):

```bash
adk web --port 8000            # inside the activated venv
# or, without activating:
uv run adk web --port 8000
```

Open **http://127.0.0.1:8000**, pick the app **`ai_newsletter`**, then in the chat send:

```
AI model news from the past 7 days, example@gmail.com

The profile/planner/search/summarize/write/verify steps run in order; the left panel
shows the agent graph and every event. The newsletter is written to `newsletters/`
(`.md` + `.html`) and, with demo mode off, emailed to `NEWSLETTER_TO_EMAIL`.

Notes for testing:
- `.env` is read **once at startup** — restart `adk web` after changing it.
- The recipient comes from the chat message if one is present, otherwise `NEWSLETTER_TO_EMAIL`.
- A run takes 2–4 minutes (Tavily searches + several LLM calls). Progress is in `logs/ai_newsletter_runtime.log`.
- A message with fewer than 3 words is refused on purpose (it would otherwise invent a newsletter).

Prefer no UI? Same thing from one command:

```bash
uv run genl-run --request "EPL news from the past 7 days" --email you@gmail.com --json
```

## Requirements

- Python 3.11–3.13 (managed by `uv`; `.python-version` pins 3.13)
- A model reachable through litellm (`mistral/*`, `gemini/*`, `openrouter/*`, `openai/*`)
- A Tavily API key for search

## Setup

Covered in **Quick start** above. Keys can also be injected per run instead of stored in `.env`:

```bash
uv run --env-file /path/to/your.env genl-run --request "..."
```

## Run it

One-shot CLI (recommended, no web UI):

```bash
uv run genl-run --request "AI agent frameworks, last 14 days" --email me@example.com
uv run genl-run --request "..." --trace          # print each tool call
uv run genl-run --request "..." --json           # machine-readable result
uv run genl-run --request "..." --send           # actually send the email
```

Artifacts land in `newsletters/` as `newsletter_<timestamp>.md` and `.html`.
Demo mode (`NEWSLETTER_DEMO_MODE=1`, the default) never touches SMTP.

HTTP bridge (what the old `web-ui` called):

```bash
uv run genl-api                    # 127.0.0.1:8001, see BRIDGE_API_*
curl -s localhost:8001/health
curl -s -X POST localhost:8001/submit -H 'content-type: application/json' -d '{
  "profile": {"email": "me@example.com", "technical_level": "expert",
              "preferred_sources": ["openai.com"], "detailed_request": "AI agents"},
  "detailed_request": "AI agents, last 14 days"
}'
curl -s localhost:8001/status/<run_id>
curl -s localhost:8001/newsletter/<run_id>
curl -s localhost:8001/logs/<run_id>
```

File-inbox worker (no HTTP at all):

```bash
mkdir -p mas_inbox
echo '{"run_id":"job1","state":{"email":"me@example.com","detailed_request":"AI agents"}}' > mas_inbox/job1.json
uv run genl-worker
```

## Configuration

| Variable | Purpose |
| --- | --- |
| `DEFAULT_MODEL` | litellm model id, e.g. `gemini/gemini-2.5-flash` |
| `GOOGLE_API_KEY` / `MISTRAL_API_KEY` / `LLM_API_KEY` | provider credentials (litellm), `LLM_API_KEY` wins for all |
| `TAVILY_API_KEY` | web search |
| `NEWSLETTER_DEMO_MODE` | `1` = write HTML to `debug_newsletters/`, no SMTP |
| `SMTP_*`, `NEWSLETTER_FROM_EMAIL` | delivery |
| `NEWSLETTER_OUTPUT_DIR` | where the CLI writes `.md`/`.html` |
| `MIN_NEWSLETTER_CITATIONS` | citation floor enforced after verification |
| `LLM_MAX_CONCURRENCY`, `LLM_NUM_RETRIES`, `LLM_RETRY_*` | retry/backoff for rate limits |
| `AGENT_STATE_DUMP` | `1` dumps per-agent state to `.runs/` |

Runtime state lives in SQLite at `ai_newsletter/ai_newsletter.db` (users, article
index, run status). It is gitignored — do not commit it.

## Layout

```
ai_newsletter/agent.py             root SequentialAgent wiring
ai_newsletter/newsletter_agents.py LLM agents + litellm retry client
ai_newsletter/utility.py           callbacks, scraping, HTML/markdown rendering, SMTP, SQLite
ai_newsletter/schema.py            pydantic output schemas
ai_newsletter/runner.py            shared ADK Runner (CLI / API / worker)
ai_newsletter/cli.py               `genl-run`
ai_newsletter/bridge_api.py        `genl-api`
ai_newsletter/run_worker.py        `genl-worker`
web-ui/                            legacy Next.js form (unused; API contract kept)
```

## Known gaps

- `semantic_search_articles` is a stub returning `[]`; `vectors.py` (chromadb) is
  legacy and not installed. Historical-recommender novelty is therefore inert.
- `web-ui/` is not maintained; it only forwards form data to `/submit`.
- Run status/logs are in-memory in the bridge API (`MAX_TRACKED_RUNS`, default 50);
  completed newsletters are persisted in SQLite.
