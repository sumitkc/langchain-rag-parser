const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

interface ApiMessage {
  role: "user" | "assistant";
  content: string;
}

/** POST the conversation to /ask-streaming and yield text chunks as they stream in. */
export async function* streamAsk(
  messages: ApiMessage[],
  signal?: AbortSignal
): AsyncGenerator<string> {
  const res = await fetch(`${API_URL}/ask-streaming`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ messages }),
    signal,
  });

  if (!res.ok || !res.body) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (typeof data.detail === "string") detail = data.detail;
    } catch {
      // keep the default message
    }
    throw new Error(detail);
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  while (true) {
    const { done, value } = await reader.read();
    if (done) break;
    yield decoder.decode(value, { stream: true });
  }
}
