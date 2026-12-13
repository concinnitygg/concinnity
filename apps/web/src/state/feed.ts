// What the page knows from the server's feed: the calls every client made, the
// log, the session, the MCP clients that greeted the server, the config and the
// project folders. Each event the server sends is folded in by `reduce`.
//
// The server numbers its events. What the page reads itself is marked with the
// number of the last session, config or projects event before the read, and is
// folded in only when no later event of its kind has been, so an old read never
// hides a newer event. Reads are also numbered as they begin, so one that began
// before another of the same kind that has been folded in is dropped.

export type Source = "ui" | "mcp";

export interface LoggedError {
  key: string;
  message: string;
  count: number;
}

// A session as `session-status` reports it.
export interface SessionStatus {
  open: boolean;
  world?: string;
  project?: string;
  graphics_api?: string;
  graphics_validation?: boolean;
  frame?: number;
  end?: string;
  ended?: string;
  errors?: LoggedError[];
}

// One event, as the server numbers it.
export type FeedEvent = { seq: number } & EventBody;

export type EventBody =
  | {
      kind: "call";
      id: number;
      source: Source;
      name: string;
      arguments: Record<string, unknown>;
      at: number;
    }
  | { kind: "answer"; id: number; ok: boolean; reply: unknown; ms: number }
  | { kind: "session"; status: SessionStatus }
  | { kind: "log"; level: string; target: string; message: string; at: number }
  | { kind: "client"; name: string; version: string; at: number }
  | { kind: "config"; values: Record<string, unknown> }
  | { kind: "projects"; folders: string[] };

export interface CallEntry {
  id: number;
  source: Source;
  name: string;
  arguments: Record<string, unknown>;
  at: number;
  answer?: { ok: boolean; reply: unknown; ms: number };
}

export interface LogEntry {
  seq: number;
  level: string;
  target: string;
  message: string;
  at: number;
}

export interface ClientEntry {
  name: string;
  version: string;
  first: number;
  last: number;
  greetings: number;
}

// What the page reads itself, beside the feed.
export type Known = "session" | "config" | "projects";

export interface FeedState {
  calls: CallEntry[];
  logs: LogEntry[];
  clients: ClientEntry[];
  session: SessionStatus | null;
  config: Record<string, unknown> | null;
  projects: string[] | null;
  // The feed's number as of what each of those last came from.
  revs: Record<Known, number>;
  // The number of the read each of those was last read by.
  reads: Record<Known, number>;
  seq: number;
}

export const MAX_CALLS = 500;
export const MAX_LOGS = 1000;

const UNREAD: Record<Known, number> = { session: -1, config: -1, projects: -1 };

export const EMPTY: FeedState = {
  calls: [],
  logs: [],
  clients: [],
  session: null,
  config: null,
  projects: null,
  revs: UNREAD,
  reads: UNREAD,
  seq: 0,
};

export type Patch = Partial<Pick<FeedState, Known>>;

export type Action =
  | { type: "event"; event: FeedEvent }
  // A new connection, which replays the server's kept events. The server may
  // have started again, numbering its events from the start.
  | { type: "fresh" }
  // What the page's read numbered `read` gave, begun after the feed reached
  // `rev`.
  | { type: "known"; rev: number; read: number; patch: Patch };

export function reduce(state: FeedState, action: Action): FeedState {
  switch (action.type) {
    case "fresh":
      return { ...state, calls: [], logs: [], clients: [], revs: UNREAD, reads: UNREAD };
    case "known":
      return known(state, action.rev, action.read, action.patch);
    case "event":
      return apply(state, action.event);
  }
}

function known(state: FeedState, rev: number, read: number, patch: Patch): FeedState {
  const next = { ...state, revs: { ...state.revs }, reads: { ...state.reads } };
  for (const key of Object.keys(patch) as Known[]) {
    if (rev < state.revs[key] || read < state.reads[key]) continue;
    next.revs[key] = rev;
    next.reads[key] = read;
    if (key === "session") next.session = patch.session ?? null;
    if (key === "config") next.config = patch.config ?? null;
    if (key === "projects") next.projects = patch.projects ?? null;
  }
  return next;
}

// `state` with `key` as of event `seq`.
function revised(state: FeedState, key: Known, seq: number): Record<Known, number> {
  return { ...state.revs, [key]: seq };
}

function apply(state: FeedState, event: FeedEvent): FeedState {
  switch (event.kind) {
    case "call": {
      const call = { id: event.id, source: event.source, name: event.name, arguments: event.arguments, at: event.at };
      return { ...state, calls: capped([...state.calls, call], MAX_CALLS) };
    }
    case "answer": {
      const at = state.calls.findLastIndex((call) => call.id === event.id);
      if (at === -1) return state;
      const calls = state.calls.slice();
      calls[at] = { ...calls[at], answer: { ok: event.ok, reply: event.reply, ms: event.ms } };
      return { ...state, calls };
    }
    case "session":
      if (event.seq <= state.revs.session) return state;
      return { ...state, session: event.status, revs: revised(state, "session", event.seq) };
    case "log": {
      const line = { seq: state.seq, level: event.level, target: event.target, message: event.message, at: event.at };
      const logs = capped([...state.logs, line], MAX_LOGS);
      return { ...state, logs, seq: state.seq + 1 };
    }
    case "client":
      return { ...state, clients: greeted(state.clients, event) };
    case "config":
      if (event.seq <= state.revs.config) return state;
      return { ...state, config: event.values, revs: revised(state, "config", event.seq) };
    case "projects":
      if (event.seq <= state.revs.projects) return state;
      return { ...state, projects: event.folders, revs: revised(state, "projects", event.seq) };
  }
}

function greeted(clients: ClientEntry[], event: { name: string; version: string; at: number }) {
  const known = clients.find((c) => c.name === event.name && c.version === event.version);
  if (!known) {
    const client = { name: event.name, version: event.version, first: event.at, last: event.at, greetings: 1 };
    return [...clients, client];
  }
  return clients.map((c) =>
    c === known ? { ...c, last: event.at, greetings: c.greetings + 1 } : c,
  );
}

function capped<T>(items: T[], max: number): T[] {
  return items.length > max ? items.slice(items.length - max) : items;
}

// The log lines a reload wrote, newest last.
export function reloads(logs: LogEntry[]): LogEntry[] {
  return logs.filter((line) => line.target.includes("hot_reload"));
}
