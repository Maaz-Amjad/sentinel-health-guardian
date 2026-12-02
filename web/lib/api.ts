import type { ChatEvent, Connection } from "./types";

export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}

function headers(conn: Connection, extra: Record<string, string> = {}): Record<string, string> {
  const result: Record<string, string> = { ...extra };
  if (conn.apiKey) result["X-API-Key"] = conn.apiKey;
  if (conn.approverKey) result["X-Approver-Key"] = conn.approverKey;
  return result;
}

async function failure(response: Response): Promise<ApiError> {
  let detail = response.statusText;
  try {
    const body = await response.json();
    detail = typeof body.detail === "string" ? body.detail : (body.error ?? detail);
  } catch {
    /* no JSON body */
  }
  return new ApiError(response.status, `${response.status}: ${detail}`);
}

export async function request<T>(
  conn: Connection,
  path: string,
  init: { method?: string; body?: unknown } = {},
): Promise<T> {
  const response = await fetch(`${conn.baseUrl}${path}`, {
    method: init.method ?? "GET",
    headers: headers(conn, init.body === undefined ? {} : { "Content-Type": "application/json" }),
    body: init.body === undefined ? undefined : JSON.stringify(init.body),
  });
  if (!response.ok) throw await failure(response);
  return (await response.json()) as T;
}

/** The chat stream: one JSON object per line, delivered as the server produces them. */
export async function* streamChat(
  conn: Connection,
  message: string,
  signal?: AbortSignal,
): AsyncGenerator<ChatEvent> {
  const response = await fetch(`${conn.baseUrl}/chat/stream`, {
    method: "POST",
    headers: headers(conn, { "Content-Type": "application/json" }),
    body: JSON.stringify({ message }),
    signal,
  });
  if (!response.ok || !response.body) throw await failure(response);
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let newline = buffer.indexOf("\n");
    while (newline >= 0) {
      const line = buffer.slice(0, newline).trim();
      buffer = buffer.slice(newline + 1);
      if (line) yield JSON.parse(line) as ChatEvent;
      newline = buffer.indexOf("\n");
    }
  }
  if (buffer.trim()) yield JSON.parse(buffer) as ChatEvent;
}

export function describe(error: unknown): string {
  return error instanceof Error ? error.message : "Something went wrong.";
}
