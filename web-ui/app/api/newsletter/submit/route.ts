import { NextRequest, NextResponse } from "next/server";
import { buildMasPayload, validateFormInput } from "@/lib/mas-request";
import { NewsletterFormInput } from "@/types/mas";

const FORWARD_URL = process.env.MAS_SUBMIT_URL;
const FORWARD_API_KEY = process.env.MAS_SUBMIT_API_KEY;

async function forwardToMas(payload: unknown) {
  if (!FORWARD_URL) {
    return { forwarded: false, reason: "MAS_SUBMIT_URL not configured" };
  }

  const response = await fetch(FORWARD_URL, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      ...(FORWARD_API_KEY
        ? {
            Authorization: `Bearer ${FORWARD_API_KEY}`,
          }
        : {}),
    },
    body: JSON.stringify(payload),
  });

  const responseText = await response.text();
  return {
    forwarded: true,
    ok: response.ok,
    status: response.status,
    body: responseText,
  };
}

export async function POST(request: NextRequest) {
  try {
    const body = (await request.json()) as NewsletterFormInput;
    const errors = validateFormInput(body);

    if (errors.length > 0) {
      return NextResponse.json({ error: errors.join(" ") }, { status: 400 });
    }

    const masPayload = buildMasPayload(body);
    const forwardResult = await forwardToMas(masPayload);

    return NextResponse.json(
      {
        message: "Payload prepared successfully.",
        masPayload,
        delivery: forwardResult,
      },
      { status: 200 },
    );
  } catch (error) {
    return NextResponse.json(
      {
        error:
          error instanceof Error ? error.message : "Unexpected server error",
      },
      { status: 500 },
    );
  }
}
