// What the page knows from the server's feed: the log, the status of long
// tasks, the session, the settings, the project folders, the page's export and
// the prompt's runs.
// Each event the server sends is folded in by `reduce`.
//
// The server numbers its events. What the page reads itself is marked with the
// number of the last session, settings, projects or export event before the read, and is
// folded in only when no later event of its kind has been, so an old read never
// hides a newer event. Reads are also numbered as they begin, so one that began
// before another of the same kind that has been folded in is dropped.

import { foldRuns, type RunView, type Runs } from "./agent";
import type { ExportView } from "./export";
import type { Folder } from "./folders";

export interface LoggedError {
  key: string;
  message: string;
  count: number;
}

// Where a session stands: its child cooks and opens it, runs it, has stopped
// answering, is stopping it, or is gone, as asked or by a crash.
export type SessionState = "starting" | "running" | "not_responding" | "stopping" | "ended" | "crashed";

// How a session's process exited.
export interface ExitStatus {
  code: number | null;
  signal: number | null;
  reason: string;
}

// A session as `session-status` reports it.
export interface SessionStatus {
  open: boolean;
  state?: SessionState;
  // The process the session runs in.
  pid?: number;
  world?: string;
  project?: string;
  // What the open named, by its `AppConfig` name or its file in the project.
  // Both are null when it named neither.
  app?: string | null;
  file?: string | null;
  graphics_api?: string;
  graphics_validation?: boolean;
  play?: boolean;
  bench?: boolean;
  demo?: boolean;
  // Whether a worker opened it to look at its own work.
  look?: boolean;
  frame?: number;
  end?: string;
  ended?: string;
  errors?: LoggedError[];
  // The limits in the tool's settings that hold the app under what it asks
  // for, by name.
  capped?: string[];
  // Once its process has exited.
  exit?: ExitStatus;
  // The last lines its process wrote to stderr, once it has exited.
  stderr_tail?: string[];
}

// One event, as the server numbers it.
export type FeedEvent = { seq: number } & EventBody;

export type EventBody =
  | { kind: "session"; status: SessionStatus }
  | { kind: "log"; level: string; target: string; message: string; at: number }
  | { kind: "settings"; values: Record<string, unknown> }
  | { kind: "projects"; folders: Folder[] }
  | ({ kind: "status" } & Omit<StatusLine, "seq">)
  | { kind: "export"; export: ExportView | null }
  | ({ kind: "agent" } & RunView);

export interface LogEntry {
  seq: number;
  level: string;
  target: string;
  message: string;
  at: number;
}

// Where a long task stands.
export type StatusState = "running" | "done" | "failed";

// One status line of a long task. Every line of one task shares its `run`.
export interface StatusLine {
  seq: number;
  run: number;
  line: string;
  // How much of the task is done, from 0 to 1, when it can say.
  progress: number | null;
  state: StatusState;
  at: number;
}

// What the page reads itself, beside the feed.
export type Known = "session" | "settings" | "projects" | "export";

export interface FeedState {
  logs: LogEntry[];
  statuses: StatusLine[];
  // When each run began and whether it has ended, kept as its early lines are
  // dropped.
  runStarts: Record<number, RunStart>;
  session: SessionStatus | null;
  settings: Record<string, unknown> | null;
  projects: Folder[] | null;
  // The export going on or the last one, until it is dismissed.
  export: ExportView | null;
  // The prompt's runs, from the feed and from `agent/status`.
  runs: Runs;
  // The feed's number as of what each of those last came from.
  revs: Record<Known, number>;
  // The number of the read each of those was last read by.
  reads: Record<Known, number>;
  seq: number;
}

export const MAX_LOGS = 1000;
export const MAX_STATUSES = 500;
// The most runs whose start is kept.
export const MAX_RUNS = 100;

// When a run began, and whether a done or failed line has ended it.
export interface RunStart {
  at: number;
  ended: boolean;
}

const UNREAD: Record<Known, number> = { session: -1, settings: -1, projects: -1, export: -1 };

export const EMPTY: FeedState = {
  logs: [],
  statuses: [],
  runStarts: {},
  session: null,
  settings: null,
  projects: null,
  export: null,
  runs: {},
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
  | { type: "known"; rev: number; read: number; patch: Patch }
  // Runs `agent/status` read, folded in where not older.
  | { type: "runs"; runs: RunView[] };

export function reduce(state: FeedState, action: Action): FeedState {
  switch (action.type) {
    case "fresh":
      return { ...state, logs: [], statuses: [], runStarts: {}, revs: UNREAD, reads: UNREAD };
    case "known":
      return known(state, action.rev, action.read, action.patch);
    case "event":
      return apply(state, action.event);
    case "runs": {
      const runs = foldRuns(state.runs, action.runs, true);
      return runs === state.runs ? state : { ...state, runs };
    }
  }
}

function known(state: FeedState, rev: number, read: number, patch: Patch): FeedState {
  const next = { ...state, revs: { ...state.revs }, reads: { ...state.reads } };
  for (const key of Object.keys(patch) as Known[]) {
    if (rev < state.revs[key] || read < state.reads[key]) continue;
    next.revs[key] = rev;
    next.reads[key] = read;
    if (key === "session") next.session = patch.session ?? null;
    if (key === "settings") next.settings = patch.settings ?? null;
    if (key === "projects") next.projects = patch.projects ?? null;
    if (key === "export") next.export = patch.export ?? null;
  }
  return next;
}

// `state` with `key` as of event `seq`.
function revised(state: FeedState, key: Known, seq: number): Record<Known, number> {
  return { ...state.revs, [key]: seq };
}

function apply(state: FeedState, event: FeedEvent): FeedState {
  switch (event.kind) {
    case "session":
      if (event.seq <= state.revs.session) return state;
      return { ...state, session: event.status, revs: revised(state, "session", event.seq) };
    case "log": {
      const line = { seq: state.seq, level: event.level, target: event.target, message: event.message, at: event.at };
      const logs = capped([...state.logs, line], MAX_LOGS);
      return { ...state, logs, seq: state.seq + 1 };
    }
    case "status": {
      const line = {
        seq: event.seq,
        run: event.run,
        line: event.line,
        progress: event.progress,
        state: event.state,
        at: event.at,
      };
      const statuses = capped([...state.statuses, line], MAX_STATUSES);
      return { ...state, statuses, runStarts: runStarts(state.runStarts, line, statuses) };
    }
    case "settings":
      if (event.seq <= state.revs.settings) return state;
      return { ...state, settings: event.values, revs: revised(state, "settings", event.seq) };
    case "projects":
      if (event.seq <= state.revs.projects) return state;
      return { ...state, projects: event.folders, revs: revised(state, "projects", event.seq) };
    case "export":
      if (event.seq <= state.revs.export) return state;
      return { ...state, export: event.export, revs: revised(state, "export", event.seq) };
    case "agent": {
      const runs = foldRuns(state.runs, [event]);
      return runs === state.runs ? state : { ...state, runs };
    }
  }
}

function capped<T>(items: T[], max: number): T[] {
  return items.length > max ? items.slice(items.length - max) : items;
}

// What a crashed session's process last wrote to stderr, or null when there is
// none to show.
export function crashOutput(session: SessionStatus | null): string | null {
  if (session?.open !== false || session.state !== "crashed") return null;
  const lines = session.stderr_tail ?? [];
  return lines.length > 0 ? lines.join("\n") : null;
}

// How many of the log's lines are errors.
export function errorCount(logs: LogEntry[]): number {
  return logs.filter((line) => line.level === "ERROR").length;
}

// When each run began, with `line` the newest. A run is kept while it has lines
// in `statuses` or has not ended, up to the latest MAX_RUNS runs.
function runStarts(
  starts: Record<number, RunStart>,
  line: StatusLine,
  statuses: StatusLine[],
): Record<number, RunStart> {
  const start = {
    at: starts[line.run]?.at ?? line.at,
    ended: starts[line.run]?.ended === true || line.state !== "running",
  };
  const listed = new Set(statuses.map((kept) => kept.run));
  const runs = Object.entries({ ...starts, [line.run]: start })
    .filter(([run, kept]) => listed.has(Number(run)) || !kept.ended)
    .sort(([a], [b]) => Number(a) - Number(b))
    .slice(-MAX_RUNS);
  return Object.fromEntries(runs);
}
