import { NextRequest, NextResponse } from "next/server";

const FORWARD_BASE_URL = process.env.MAS_SUBMIT_URL
  ? new URL(process.env.MAS_SUBMIT_URL).origin
  : "http://127.0.0.1:8001";

export async function GET(request: NextRequest) {
  const { searchParams } = new URL(request.url);
  const runId = searchParams.get("run_id");

  if (!runId) {
    return NextResponse.json({ error: "run_id is required" }, { status: 400 });
  }

  try {
    const res = await fetch(`${FORWARD_BASE_URL}/logs/${runId}`);
    if (!res.ok) {
      if (res.status === 404) {
        return NextResponse.json({ logs: [] }, { status: 200 });
      }
      throw new Error("Failed to forward status check");
    }

    const data = await res.json();
    return NextResponse.json({ logs: data.logs || [] }, { status: 200 });
  } catch (err: unknown) {
    const errorMessage = err instanceof Error ? err.message : String(err);
    return NextResponse.json({ error: errorMessage }, { status: 500 });
  }
}
