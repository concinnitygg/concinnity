// Calls to the server's `/api`: JSON-RPC carrying the server's token. The page's
// own methods answer at once; a tool call is queued with every other client's.

import { pageToken } from "./token";

export class ApiError extends Error {
  // Whether the server refused the token, as it does once it has restarted.
  readonly unauthorized: boolean;

  constructor(message: string, unauthorized = false) {
    super(message);
    this.unauthorized = unauthorized;
  }
}

// The header every call carries.
export function authorization(): Record<string, string> {
  const token = pageToken();
  return token ? { Authorization: `Bearer ${token}` } : {};
}

let nextId = 1;

// The result of `method`, or an ApiError saying why there is none.
export async function rpc<T>(method: string, params?: unknown): Promise<T> {
  const response = await fetch("/api", {
    method: "POST",
    headers: { "Content-Type": "application/json", ...authorization() },
    body: JSON.stringify({ jsonrpc: "2.0", id: nextId++, method, params }),
  });
  if (!response.ok) {
    throw new ApiError(await response.text(), response.status === 401);
  }
  const message = await response.json();
  if (message.error) {
    throw new ApiError(message.error.message);
  }
  return message.result as T;
}

// Change the tool's settings for all projects to `values`, and answer with all
// of them as they are then.
export async function setSettings(values: Record<string, unknown>): Promise<{ settings: Record<string, unknown> }> {
  const changed = await rpc<{ values: Record<string, unknown> }>("settings/set", { values });
  return { settings: changed.values };
}

// A tool's reply: `ok`, then the tool's fields or its `error`.
export interface Reply {
  ok: boolean;
  error?: string;
  [field: string]: unknown;
}

// Call the tool `name`, as an MCP client would.
export async function callTool(name: string, args: Record<string, unknown> = {}): Promise<Reply> {
  const result = await rpc<{ content: { text: string }[] }>("tools/call", {
    name,
    arguments: args,
  });
  return parseReply(result.content[0]?.text ?? "");
}

export function parseReply(text: string): Reply {
  try {
    return JSON.parse(text) as Reply;
  } catch {
    return { ok: false, error: text };
  }
}
