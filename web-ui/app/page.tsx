"use client";

import React, { FormEvent, useMemo, useState, useEffect, useCallback } from "react";
import {
  CitationMode,
  NewsletterFormInput,
  NewsletterLength,
  TechnicalLevel,
  Tone,
} from "@/types/mas";

export type AgentLog = {
  event_id?: number;
  kind?: string;
  label?: string;
  agent: string;
  message: string;
  timestamp: string;
  payload?: unknown;
};

const TRACE_KIND_LABELS: Record<string, string> = {
  system: "System",
  error: "Error",
  text: "Message",
  event: "Event",
  function_call: "Tool Call",
  function_response: "Tool Response",
  state: "State",
};

function formatTracePayload(payload: unknown): string {
  if (payload === null || payload === undefined) {
    return "";
  }
  if (typeof payload === "string") {
    return payload;
  }
  try {
    return JSON.stringify(payload, null, 2);
  } catch {
    return String(payload);
  }
}

function getAgentInitials(agent: string): string {
  const parts = agent
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase() || "");
  return parts.join("") || "AI";
}

/* ---------------------------------------------------------------
   Constants
   --------------------------------------------------------------- */

const DEFAULT_FORM: NewsletterFormInput = {
  email: "",
  role: "",
  industry: "",
  topic: "",
  dateStart: "2026-03-01",
  dateEnd: "2026-03-31",
  length: "medium",
  technicalLevel: "expert",
  tone: "professional",
  citationMode: "per_sentence",
  preferredSources: [],
  extraInstructions: "",
};

const SOURCE_PRESETS = [
  "openai.com",
  "deepmind.com",
  "arxiv.org",
  "neurips.cc",
  "iclr.cc",
  "anthropic.com",
  "huggingface.co",
  "techcrunch.com",
];

const PIPELINE_STEPS = [
  { key: "planning", label: "📋 Planning", emoji: "📋" },
  { key: "research", label: "🔍 Research", emoji: "🔍" },
  { key: "writing", label: "✍️ Writing", emoji: "✍️" },
  { key: "verification", label: "✅ Verifying", emoji: "✅" },
  { key: "delivery", label: "📬 Delivery", emoji: "📬" },
];

/* ---------------------------------------------------------------
   Component
   --------------------------------------------------------------- */

export default function HomePage() {
  const [form, setForm] = useState<NewsletterFormInput>(DEFAULT_FORM);
  const [customSource, setCustomSource] = useState("");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<string>("");
  const [runId, setRunId] = useState<string | null>(null);
  const [status, setStatus] = useState<string | null>(null);
  const [newsletterHtml, setNewsletterHtml] = useState<string | null>(null);
  const [activeStepIdx, setActiveStepIdx] = useState(0);
  const [logs, setLogs] = useState<AgentLog[]>([]);

  // Animate the pipeline steps while processing
  useEffect(() => {
    let interval: NodeJS.Timeout;
    if (status === "processing") {
      interval = setInterval(() => {
        // Move forward every 5 seconds, stopping at Verifying (index 3) before completion
        setActiveStepIdx((prev) => (prev < 3 ? prev + 1 : prev));
      }, 5000);
    } else if (status === "completed") {
      setActiveStepIdx(4); // Delivery done
    } else if (status === "failed" || !status) {
      setActiveStepIdx(0);
    }
    return () => {
      if (interval) clearInterval(interval);
    };
  }, [status]);

  const sourceListText = useMemo(
    () => form.preferredSources.join(", "),
    [form.preferredSources],
  );

  /* --- Polling --- */
  const pollStatus = useCallback(async (id: string) => {
    try {
      const res = await fetch(`/api/newsletter/status?run_id=${id}`);
      if (!res.ok) throw new Error("Status check failed");
      const data = await res.json();
      setStatus(data.status);

      try {
        const logsRes = await fetch(`/api/newsletter/logs?run_id=${id}`);
        if (logsRes.ok) {
          const logsData = await logsRes.json();
          const normalizedLogs: AgentLog[] = Array.isArray(logsData.logs)
            ? logsData.logs.map((entry: Partial<AgentLog>) => ({
                event_id:
                  typeof entry.event_id === "number" ? entry.event_id : undefined,
                kind: typeof entry.kind === "string" ? entry.kind : "event",
                label: typeof entry.label === "string" ? entry.label : undefined,
                agent: entry.agent || "System",
                message: entry.message || "",
                timestamp: entry.timestamp || new Date().toISOString(),
                payload: entry.payload,
              }))
            : [];
          setLogs(normalizedLogs);
        }
      } catch (logErr) {
        console.error(logErr);
      }

      if (data.status === "completed" && data.newsletter) {
        setNewsletterHtml(data.newsletter);
        setLoading(false);
      } else if (data.status === "failed") {
        const failureReason =
          typeof data.error === "string" && data.error.trim().length > 0
            ? data.error
            : "Newsletter generation failed. Please try again.";
        setError(failureReason);
        setLogs((prev) =>
          prev.length > 0
            ? prev
            : [
                {
                  kind: "error",
                  label: "Lifecycle",
                  agent: "System",
                  message: failureReason,
                  timestamp: new Date().toISOString(),
                },
              ],
        );
        setLoading(false);
      } else {
        setTimeout(() => pollStatus(id), 3000);
      }
    } catch (err) {
      console.error(err);
      setTimeout(() => pollStatus(id), 5000);
    }
  }, []);

  /* --- Submit --- */
  const onSubmit = async (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();
    setLoading(true);
    setError(null);
    setResult("");
    setStatus(null);
    setNewsletterHtml(null);
    setLogs([]);

    try {
      const response = await fetch("/api/newsletter/submit", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(form),
      });

      const payload = await response.json();
      if (!response.ok) {
        throw new Error(payload.error || "Submission failed");
      }

      const delivery = payload.delivery;
      if (delivery && delivery.ok && delivery.body) {
        try {
          const bridgeResponse = JSON.parse(delivery.body);
          if (bridgeResponse.run_id) {
            setRunId(bridgeResponse.run_id);
            setStatus("queued");
            setResult("");
            pollStatus(bridgeResponse.run_id);
            return;
          }
        } catch (e) {
          console.error("Failed to parse bridge response", e);
        }
      }

      setResult(JSON.stringify(payload, null, 2));
      setLoading(false);
    } catch (submitError) {
      setError(
        submitError instanceof Error ? submitError.message : "Unexpected error",
      );
      setLoading(false);
    }
  };

  /* --- Source helpers --- */
  const toggleSource = (source: string) => {
    const normalized = source.trim().toLowerCase();
    if (!normalized) return;
    setForm((prev) => ({
      ...prev,
      preferredSources: prev.preferredSources.includes(normalized)
        ? prev.preferredSources.filter((s) => s !== normalized)
        : [...prev.preferredSources, normalized],
    }));
  };

  const removeSource = (source: string) => {
    setForm((prev) => ({
      ...prev,
      preferredSources: prev.preferredSources.filter((s) => s !== source),
    }));
  };

  const addCustomSource = () => {
    const normalized = customSource.trim().toLowerCase();
    if (normalized && !form.preferredSources.includes(normalized)) {
      setForm((prev) => ({
        ...prev,
        preferredSources: [...prev.preferredSources, normalized],
      }));
    }
    setCustomSource("");
  };

  const resetForm = () => {
    setForm(DEFAULT_FORM);
    setResult("");
    setError(null);
    setRunId(null);
    setStatus(null);
    setNewsletterHtml(null);
  };

  /* ---------------------------------------------------------------
     Render
     --------------------------------------------------------------- */
  return (
    <>
      {/* --- Navbar --- */}
      <nav className="navbar">
        <div className="navbar-brand">
          <div className="navbar-logo">G</div>
          <div>
            <div className="navbar-title">genl.ai</div>
            <div className="navbar-subtitle">Multi-Agent Newsletter AI</div>
          </div>
        </div>
        <div className="navbar-links">
          <a className="navbar-link active" href="#">Generate</a>
          <a className="navbar-link" href="#">History</a>
          <a className="navbar-link" href="#">How it Works</a>
        </div>
      </nav>

      <main className="page">
        {/* --- Hero --- */}
        <section className="hero">
          <div className="hero-badge">
            <span className="hero-badge-dot" />
            Multi-Agent System • Live
          </div>
          <h1>
            Agentic Newsletter<br />
            <span className="gradient-text">Generated in Minutes</span>
          </h1>
          <p className="hero-subtitle">
            Our multi-agent pipeline researches the web, synthesizes insights,
            and writes beautifully formatted newsletters — all automatically.
          </p>
        </section>

        {/* --- How It Works --- */}
        <div className="steps">
          <div className="step-card">
            <div className="step-number">1</div>
            <h3>Configure & Submit</h3>
            <p>Define your topic, audience, sources, and preferences below</p>
          </div>
          <div className="step-card">
            <div className="step-number">2</div>
            <h3>AI Researches & Writes</h3>
            <p>5 specialized agents search, summarize, write, and verify</p>
          </div>
          <div className="step-card">
            <div className="step-number">3</div>
            <h3>Review & Deliver</h3>
            <p>View the polished newsletter and receive it via email</p>
          </div>
        </div>

        {/* --- Form --- */}
        <form className="card" onSubmit={onSubmit}>
          <div className="section-header">
            <div className="section-icon">📰</div>
            <div>
              <h2>Newsletter Configuration</h2>
              <p>Tell us what you want your newsletter to cover</p>
            </div>
          </div>

          <div className="form-grid">
            {/* Email */}
            <div className="form-group">
              <label>
                <span className="label-icon">✉️</span>
                Email Address
                <span className="label-required">*</span>
              </label>
              <input
                id="email"
                type="email"
                required
                placeholder="your@email.com"
                value={form.email}
                onChange={(e) =>
                  setForm((prev) => ({ ...prev, email: e.target.value }))
                }
              />
            </div>

            {/* Topic */}
            <div className="form-group">
              <label>
                <span className="label-icon">🎯</span>
                Topic / Focus
                <span className="label-required">*</span>
              </label>
              <input
                id="topic"
                required
                placeholder="e.g. AI in Healthcare 2026"
                value={form.topic}
                onChange={(e) =>
                  setForm((prev) => ({ ...prev, topic: e.target.value }))
                }
              />
            </div>

            {/* Role */}
            <div className="form-group">
              <label>
                <span className="label-icon">👤</span>
                Your Role
              </label>
              <input
                id="role"
                placeholder="e.g. AI Engineer"
                value={form.role}
                onChange={(e) =>
                  setForm((prev) => ({ ...prev, role: e.target.value }))
                }
              />
            </div>

            {/* Industry */}
            <div className="form-group">
              <label>
                <span className="label-icon">🏢</span>
                Industry
              </label>
              <input
                id="industry"
                placeholder="e.g. Fintech, Healthcare"
                value={form.industry}
                onChange={(e) =>
                  setForm((prev) => ({ ...prev, industry: e.target.value }))
                }
              />
            </div>

            {/* Date Range */}
            <div className="form-group">
              <label>
                <span className="label-icon">📅</span>
                Start Date
                <span className="label-required">*</span>
              </label>
              <input
                id="dateStart"
                type="date"
                required
                value={form.dateStart}
                onChange={(e) =>
                  setForm((prev) => ({ ...prev, dateStart: e.target.value }))
                }
              />
            </div>

            <div className="form-group">
              <label>
                <span className="label-icon">📅</span>
                End Date
                <span className="label-required">*</span>
              </label>
              <input
                id="dateEnd"
                type="date"
                required
                value={form.dateEnd}
                onChange={(e) =>
                  setForm((prev) => ({ ...prev, dateEnd: e.target.value }))
                }
              />
            </div>

            {/* Length / Tech Level / Tone / Citation — 2-col row */}
            <div className="form-group">
              <label>
                <span className="label-icon">📐</span>
                Length
              </label>
              <select
                id="length"
                value={form.length}
                onChange={(e) =>
                  setForm((prev) => ({
                    ...prev,
                    length: e.target.value as NewsletterLength,
                  }))
                }
              >
                <option value="short">Short</option>
                <option value="medium">Medium</option>
                <option value="long">Long</option>
              </select>
            </div>

            <div className="form-group">
              <label>
                <span className="label-icon">🧠</span>
                Technical Level
              </label>
              <select
                id="technicalLevel"
                value={form.technicalLevel}
                onChange={(e) =>
                  setForm((prev) => ({
                    ...prev,
                    technicalLevel: e.target.value as TechnicalLevel,
                  }))
                }
              >
                <option value="beginner">Beginner</option>
                <option value="intermediate">Intermediate</option>
                <option value="expert">Expert</option>
              </select>
            </div>

            <div className="form-group">
              <label>
                <span className="label-icon">🎨</span>
                Tone
              </label>
              <select
                id="tone"
                value={form.tone}
                onChange={(e) =>
                  setForm((prev) => ({
                    ...prev,
                    tone: e.target.value as Tone,
                  }))
                }
              >
                <option value="professional">Professional</option>
                <option value="informal">Informal</option>
              </select>
            </div>

            <div className="form-group">
              <label>
                <span className="label-icon">📎</span>
                Citation Mode
              </label>
              <select
                id="citationMode"
                value={form.citationMode}
                onChange={(e) =>
                  setForm((prev) => ({
                    ...prev,
                    citationMode: e.target.value as CitationMode,
                  }))
                }
              >
                <option value="per_sentence">Per Sentence</option>
                <option value="per_item">Per Item</option>
              </select>
            </div>

            {/* Preferred Sources */}
            <div className="form-group full">
              <label>
                <span className="label-icon">🌐</span>
                Preferred Sources
              </label>
              <div className="source-presets">
                {SOURCE_PRESETS.map((source) => (
                  <button
                    type="button"
                    key={source}
                    className={`source-tag ${form.preferredSources.includes(source) ? "active" : ""}`}
                    onClick={() => toggleSource(source)}
                  >
                    {form.preferredSources.includes(source) ? "✓ " : "+ "}
                    {source}
                  </button>
                ))}
              </div>
              <div className="source-input-row">
                <input
                  placeholder="Add custom source domain..."
                  value={customSource}
                  onChange={(e) => setCustomSource(e.target.value)}
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      e.preventDefault();
                      addCustomSource();
                    }
                  }}
                />
                <button type="button" className="btn-sm" onClick={addCustomSource}>
                  Add
                </button>
              </div>
              {form.preferredSources.length > 0 && (
                <div className="selected-sources">
                  {form.preferredSources.map((source) => (
                    <span key={source} className="selected-chip">
                      {source}
                      <span
                        className="chip-remove"
                        onClick={() => removeSource(source)}
                      >
                        ✕
                      </span>
                    </span>
                  ))}
                </div>
              )}
            </div>

            {/* Extra Instructions */}
            <div className="form-group full">
              <label>
                <span className="label-icon">💬</span>
                Additional Instructions
              </label>
              <textarea
                id="extraInstructions"
                value={form.extraInstructions}
                onChange={(e) =>
                  setForm((prev) => ({
                    ...prev,
                    extraInstructions: e.target.value,
                  }))
                }
                placeholder="Any specific constraints, focus areas, or style preferences..."
              />
            </div>
          </div>

          {/* Actions */}
          <div className="form-actions">
            <button
              id="submit-btn"
              className="btn-primary"
              type="submit"
              disabled={loading}
            >
              {loading ? (
                <>
                  <span className="status-spinner" style={{ width: 16, height: 16, borderWidth: 2 }} />
                  Generating...
                </>
              ) : (
                <>🚀 Generate Newsletter</>
              )}
            </button>
          </div>

          <div style={{ display: "flex", justifyContent: "center", marginTop: 12 }}>
            <button
              className="btn-secondary"
              type="button"
              onClick={resetForm}
            >
              ↺ Reset Form
            </button>
          </div>

          {error && <div className="error-msg">⚠️ {error}</div>}
        </form>

        {/* --- Status Banner --- */}
        {status && (
          <div className="status-banner">
            <div className="status-header">
              <div className="status-spinner" />
              <h2>Generating Your Newsletter</h2>
              <span className={`status-badge ${status}`}>{status}</span>
            </div>

            <div className="progress-bar-container">
              <div className="progress-bar" />
            </div>

            {/* Pipeline Visualization */}
            <div className="pipeline-steps">
              {PIPELINE_STEPS.map((step, i) => (
                <React.Fragment key={step.key}>
                  <span
                    className={`pipeline-step ${
                      status === "completed"
                        ? "done"
                        : status === "processing"
                        ? i < activeStepIdx
                          ? "done"
                          : i === activeStepIdx
                          ? "active"
                          : ""
                        : ""
                    }`}
                  >
                    {step.label}
                  </span>
                  {i < PIPELINE_STEPS.length - 1 && (
                    <span className="pipeline-arrow"> → </span>
                  )}
                </React.Fragment>
              ))}
            </div>

            <p className="status-detail">
              The multi-agent pipeline is actively searching the web, synthesizing
              information, and writing your newsletter. This typically takes 1–3 minutes.
            </p>

            {/* ADK-style Trace Timeline */}
            {logs.length > 0 && (
              <div className="trace-panel">
                <div className="trace-panel-header">ADK Trace Events</div>
                <div className="trace-events-list">
                {logs.map((log, index) => (
                  <div key={index} className="trace-event-item">
                    <div className="trace-agent-side">
                      <div className="trace-agent-avatar">{getAgentInitials(log.agent)}</div>
                      <div className="trace-agent-name" title={log.agent}>{log.agent}</div>
                    </div>

                    <div className="trace-event-main">
                      <div className="trace-event-topline">
                        <span className="trace-event-id">#{log.event_id ?? index + 1}</span>
                        <span className={`trace-kind-chip trace-kind-${log.kind || "event"}`}>
                          {TRACE_KIND_LABELS[log.kind || "event"] || "Event"}
                        </span>
                        {log.label && <span className="trace-label-chip">{log.label}</span>}
                        <span className="trace-time">{new Date(log.timestamp).toLocaleTimeString()}</span>
                      </div>

                      {log.message && <div className="trace-message">{log.message}</div>}

                      {log.payload !== undefined && log.payload !== null && (
                        <pre className="trace-payload">{formatTracePayload(log.payload)}</pre>
                      )}
                    </div>
                  </div>
                ))}
              </div>
              </div>
            )}
          </div>
        )}

        {/* --- Newsletter Result --- */}
        {newsletterHtml && (
          <div className="newsletter-result">
            <div className="newsletter-content">
              <h2>
                ✨ Your AI Newsletter is Ready
              </h2>
              <div
                className="newsletter-body"
                dangerouslySetInnerHTML={{
                  __html: newsletterHtml.replace(/\n/g, "<br/>"),
                }}
              />
            </div>
          </div>
        )}

        {/* --- Debug Fallback --- */}
        {result && !newsletterHtml && !status && (
          <div className="debug-result">
            <div className="card">
              <div className="section-header">
                <div className="section-icon">🔧</div>
                <div>
                  <h2>Debug Response</h2>
                </div>
              </div>
              <pre className="pre">{result}</pre>
            </div>
          </div>
        )}

        {/* --- Footer --- */}
        <footer className="footer">
          <p>
            {/* Built with ❤️ using Google ADK &amp; Multi-Agent Architecture —{" "} */}
            Note: Newsletter may contain errors. Please use them as guidance and apply your own judgment. Questions or feedback? Contact us at zawlinnhtet@uit.edu.mm
            {/* <a href="#">NeuralBrief</a> © 2026 */}
          </p>
        </footer>
      </main>
    </>
  );
}
