import { describe, expect, it } from "vitest";
import type { RunState, RunView } from "./agent";
import {
  crashOutput,
  EMPTY,
  errorCount,
  MAX_LOGS,
  MAX_RUNS,
  MAX_STATUSES,
  reduce,
  type EventBody,
  type FeedState,
} from "./feed";
import type { ExportView } from "./export";
import type { Folder } from "./folders";
import type { StatusState } from "./status";

const ARENA: Folder = { id: "a1", path: "/work/arena", name: "arena", parent: "/work", started: true, removable: false };

// `events` folded in, numbered from `first`.
function fold(events: EventBody[], state: FeedState = EMPTY, first = 1): FeedState {
  return events.reduce(
    (s, event, n) => reduce(s, { type: "event", event: { seq: first + n, ...event } }),
    state,
  );
}

const log = (message: string, level = "WARN"): EventBody => ({
  kind: "log",
  level,
  target: "concinnity",
  message,
  at: 1,
});

describe("reduce", () => {
  it("keeps the most recent log lines, each with its own number", () => {
    const lines = Array.from({ length: MAX_LOGS + 2 }, (_, n) => log(`line ${n}`));
    const state = fold(lines);
    expect(state.logs).toHaveLength(MAX_LOGS);
    expect(state.logs[0].message).toBe("line 2");
    expect(new Set(state.logs.map((l) => l.seq)).size).toBe(MAX_LOGS);
  });

  it("keeps where the session stands, its process, and how that exited", () => {
    const exit = { code: null, signal: 11, reason: "killed by signal 11 (SIGSEGV)" };
    const state = fold([
      { kind: "session", status: { open: true, state: "not_responding", pid: 42, frame: 7 } },
      { kind: "session", status: { open: false, state: "crashed", exit, stderr_tail: ["segfault"] } },
    ]);
    expect(state.session).toEqual({ open: false, state: "crashed", exit, stderr_tail: ["segfault"] });
    expect(state.revs.session).toBe(2);
  });

  it("follows the session, settings and projects, and a fresh link forgets the replayed lists", () => {
    const state = fold([
      log("x"),
      { kind: "session", status: { open: true, world: "app.jsonl" } },
      { kind: "settings", values: { mcp: false } },
      { kind: "projects", folders: [ARENA] },
    ]);
    const fresh = reduce(state, { type: "fresh" });
    expect(fresh.logs).toEqual([]);
    expect(fresh.session?.world).toBe("app.jsonl");
    expect(fresh.settings).toEqual({ mcp: false });
    expect(fresh.projects).toEqual([ARENA]);
  });
});

describe("export", () => {
  it("follows the export until it is dismissed, and drops a read older than that", () => {
    const view: ExportView = {
      run: 3,
      folder: ARENA.path,
      file: "assets/app.jsonl",
      name: "Arena",
      state: "running",
      path: null,
      error: null,
    };
    const running = fold([{ kind: "export", export: view }]);
    expect(running.export).toEqual(view);
    const gone = fold([{ kind: "export", export: null }], running, 2);
    expect(gone.export).toBeNull();
    expect(reduce(gone, { type: "known", rev: 1, read: 1, patch: { export: view } }).export).toBeNull();
    expect(reduce(gone, { type: "known", rev: 2, read: 1, patch: { export: view } }).export).toEqual(view);
  });
});

describe("agent", () => {
  const view = (rev: number, state: RunState): RunView => ({
    id: "7",
    folder: "/work/arena",
    prompt: "add a lamp",
    state,
    rev,
    started: 7,
    ended: null,
    coordinator: null,
    tasks: [],
    spend: { tokens: 0 },
    summary: null,
    decisions: [],
    files: [],
    others: [],
    error: null,
    undoable: false,
    elsewhere: [],
    elsewhere_count: 0,
  });

  it("follows a run by its revision, from the feed and from reads, across a fresh link", () => {
    let state = fold([{ kind: "agent", ...view(2, "working") }]);
    state = reduce(state, { type: "runs", runs: [view(1, "starting")] });
    expect(state.runs["7"].state).toBe("working");
    state = fold([{ kind: "agent", ...view(3, "done") }], state, 2);
    expect(reduce(state, { type: "fresh" }).runs["7"].state).toBe("done");
  });
});

describe("status", () => {
  const status = (run: number, line: string, at = 1, state: StatusState = "running"): EventBody => ({
    kind: "status",
    run,
    line,
    progress: null,
    state,
    at,
  });

  it("keeps the most recent status lines, and a fresh link forgets them", () => {
    const lines = Array.from({ length: MAX_STATUSES + 1 }, (_, n) => status(1, `line ${n}`));
    const state = fold(lines);
    expect(state.statuses).toHaveLength(MAX_STATUSES);
    expect(state.statuses[0]).toMatchObject({ seq: 2, run: 1, line: "line 1" });
    expect(reduce(state, { type: "fresh" }).statuses).toEqual([]);
  });

  it("keeps when a run began after its first lines are dropped, and forgets a run with none left", () => {
    const first = [status(1, "old", 5), status(2, "start", 10)];
    const later = Array.from({ length: MAX_STATUSES }, (_, n) => status(2, `line ${n}`, 20 + n));
    const state = fold([...first, ...later]);
    expect(state.statuses[0].at).toBe(20);
    expect(state.runStarts).toEqual({ 1: { at: 5, ended: false }, 2: { at: 10, ended: false } });
    expect(reduce(state, { type: "fresh" }).runStarts).toEqual({});
  });

  it("keeps a running run's start while another floods the history, and drops an ended one", () => {
    const flood = (run: number, from: number) =>
      Array.from({ length: MAX_STATUSES }, (_, n) => status(run, `line ${n}`, from + n));
    const state = fold([
      status(1, "downloading", 10),
      status(2, "done", 11, "done"),
      ...flood(3, 100),
      status(1, "unpacking", 900),
    ]);
    expect(state.runStarts[1]).toEqual({ at: 10, ended: false });
    expect(state.runStarts[2]).toBeUndefined();
    const ended = fold([status(1, "installed", 901, "done"), ...flood(3, 1000)], state, 2000);
    expect(ended.runStarts[1]).toBeUndefined();
  });

  it("keeps at most MAX_RUNS starts", () => {
    const runs = Array.from({ length: MAX_RUNS + 5 }, (_, n) => status(n + 1, "running", n));
    const state = fold(runs);
    expect(Object.keys(state.runStarts)).toHaveLength(MAX_RUNS);
    expect(state.runStarts[MAX_RUNS + 5]).toEqual({ at: MAX_RUNS + 4, ended: false });
  });
});

describe("known", () => {
  it("never puts an older read over a newer event", () => {
    const set = fold([{ kind: "settings", values: { mcp: false } }], EMPTY, 5);
    const stale = reduce(set, { type: "known", rev: 4, read: 1, patch: { settings: { mcp: true }, projects: [ARENA] } });
    expect(stale.settings).toEqual({ mcp: false });
    expect(stale.projects).toEqual([ARENA]);
    const current = reduce(set, { type: "known", rev: 5, read: 1, patch: { settings: { mcp: true } } });
    expect(current.settings).toEqual({ mcp: true });
  });

  it("never puts a replayed event over a newer read", () => {
    const read = reduce(EMPTY, { type: "known", rev: 7, read: 1, patch: { session: { open: true, frame: 60 } } });
    const replayed = fold([{ kind: "session", status: { open: true } }], read, 3);
    expect(replayed.session).toEqual({ open: true, frame: 60 });
    const later = fold([{ kind: "session", status: { open: false } }], replayed, 8);
    expect(later.session).toEqual({ open: false });
  });

  it("never puts an older read over a newer one of the same number", () => {
    const newer = reduce(EMPTY, { type: "known", rev: 2, read: 5, patch: { session: { open: true, frame: 61 } } });
    const older = reduce(newer, { type: "known", rev: 2, read: 4, patch: { session: { open: true, frame: 1 } } });
    expect(older.session?.frame).toBe(61);
    const event = fold([{ kind: "session", status: { open: false } }], older, 3);
    expect(event.session).toEqual({ open: false });
  });

  it("takes any read again once a fresh link may number from the start", () => {
    const set = fold([{ kind: "settings", values: { mcp: false } }], EMPTY, 9);
    const fresh = reduce(set, { type: "fresh" });
    const read = reduce(fresh, { type: "known", rev: 0, read: 1, patch: { settings: { mcp: true } } });
    expect(read.settings).toEqual({ mcp: true });
  });
});

describe("errorCount", () => {
  it("counts the lines logged as errors", () => {
    const state = fold([log("a"), log("b", "ERROR"), log("c", "ERROR")]);
    expect(errorCount(state.logs)).toBe(2);
  });
});

describe("crashOutput", () => {
  const exit = { code: 101, signal: null, reason: "exited with code 101 (a panic)" };

  it("shows what a crashed session wrote last", () => {
    const stderr_tail = ["thread 'main' panicked", "at src/app.rs:9"];
    expect(crashOutput({ open: false, state: "crashed", exit, stderr_tail })).toBe(
      "thread 'main' panicked\nat src/app.rs:9",
    );
  });

  it("shows nothing for a session that is open, ended as asked, or wrote nothing", () => {
    expect(crashOutput({ open: false, state: "crashed", exit, stderr_tail: [] })).toBeNull();
    expect(crashOutput({ open: false, state: "ended", stderr_tail: ["closed"] })).toBeNull();
    expect(crashOutput({ open: true, state: "running" })).toBeNull();
    expect(crashOutput(null)).toBeNull();
  });
});
