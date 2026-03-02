# Newsletter Web UI (Next.js)

This app gives you a structured form so users do **not** need to write a strict prompt format.

## What it does

- Collects required fields for your current MAS pipeline (`email`, `detailed_request`, preferred sources, technical level, etc.)
- Builds a normalized payload matching your backend expectations
- Optionally forwards the payload to your MAS endpoint

## Payload contract

The API route (`/api/newsletter/submit`) returns/builds:

```json
{
  "profile": {
    "email": "user@example.com",
    "technical_level": "expert",
    "preferred_sources": ["deepmind.com", "openai.com"],
    "detailed_request": "..."
  },
  "detailed_request": "...",
  "current_date": "2026-02-25"
}
```

## Run locally

```bash
cd web-ui
npm install
npm run dev
```

Open `http://localhost:3000`.

## Optional forwarding to MAS backend

Create `.env.local` in `web-ui`:

```bash
MAS_SUBMIT_URL=http://localhost:8000/your-adk-endpoint
MAS_SUBMIT_API_KEY=optional_api_key
```

If `MAS_SUBMIT_URL` is missing, the app still works in "payload preview" mode.

## Ready-to-use Python bridge in this repo

A minimal FastAPI bridge is included at [AI_Newsletter/bridge_api.py](../AI_Newsletter/bridge_api.py).

Run it from project root:

```bash
pip install fastapi uvicorn email-validator
uvicorn AI_Newsletter.bridge_api:app --reload --port 8000
```

Then set:

```bash
MAS_SUBMIT_URL=http://localhost:8000/submit
```

## Next step to fully wire ADK

Expose one HTTP endpoint in your Python side that accepts this payload and starts the ADK run with:

- `state.profile`
- `state.email`
- `state.detailed_request`
- `state.current_date`

Then point `MAS_SUBMIT_URL` to that endpoint.
