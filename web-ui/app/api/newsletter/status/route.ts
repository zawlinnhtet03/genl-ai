import { NextRequest, NextResponse } from "next/server";

const FORWARD_URL = process.env.MAS_SUBMIT_URL; // e.g. http://localhost:8000/submit

export async function GET(
  request: NextRequest,
) {
  const searchParams = request.nextUrl.searchParams;
  const run_id = searchParams.get("run_id");

  if (!run_id) {
    return NextResponse.json({ error: "run_id is required" }, { status: 400 });
  }

  if (!FORWARD_URL) {
    return NextResponse.json({ error: "MAS_SUBMIT_URL not defined" }, { status: 500 });
  }

  try {
    // deduce base URL from FORWARD_URL
    const parsedUrl = new URL(FORWARD_URL);
    const baseUrl = `${parsedUrl.protocol}//${parsedUrl.host}`;
    
    // 1. check status
    const statusResp = await fetch(`${baseUrl}/status/${run_id}`);
    
    if (!statusResp.ok) {
       return NextResponse.json({ error: `Backend returned ${statusResp.status}` }, { status: statusResp.status });
    }
    
    const statusData = await statusResp.json();
    
    // 2. if completed, fetch newsletter
    if (statusData.status === "completed") {
        const newsResp = await fetch(`${baseUrl}/newsletter/${run_id}`);
        if (newsResp.ok) {
            const newsData = await newsResp.json();
            statusData.newsletter = newsData.newsletter_md;
        }
    }

    if (statusData.status === "failed" && statusData.error) {
      statusData.error = String(statusData.error);
    }
    
    return NextResponse.json(statusData, { status: 200 });
    
  } catch (error) {
    return NextResponse.json(
      { error: error instanceof Error ? error.message : "Proxy fetch failed" },
      { status: 500 }
    );
  }
}
