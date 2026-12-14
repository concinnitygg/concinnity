import { describe, expect, it } from "vitest";
import { EMPTY, errorCount, MAX_LOGS, MAX_STATUSES, reduce, type EventBody, type FeedState } from "./feed";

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

  it("follows the session, config and projects, and a fresh link forgets the replayed lists", () => {
    const state = fold([
      log("x"),
      { kind: "session", status: { open: true, world: "app.jsonl" } },
      { kind: "config", values: { mcp: false } },
      { kind: "projects", folders: ["/work/arena"] },
    ]);
    const fresh = reduce(state, { type: "fresh" });
    expect(fresh.logs).toEqual([]);
    expect(fresh.session?.world).toBe("app.jsonl");
    expect(fresh.config).toEqual({ mcp: false });
    expect(fresh.projects).toEqual(["/work/arena"]);
  });
});

describe("status", () => {
  const status = (run: number, line: string, at = 1): EventBody => ({
    kind: "status",
    run,
    line,
    progress: null,
    state: "running",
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
    expect(state.runStarts).toEqual({ 2: 10 });
    expect(reduce(state, { type: "fresh" }).runStarts).toEqual({});
  });
});

describe("known", () => {
  it("never puts an older read over a newer event", () => {
    const set = fold([{ kind: "config", values: { mcp: false } }], EMPTY, 5);
    const stale = reduce(set, { type: "known", rev: 4, read: 1, patch: { config: { mcp: true }, projects: ["/a"] } });
    expect(stale.config).toEqual({ mcp: false });
    expect(stale.projects).toEqual(["/a"]);
    const current = reduce(set, { type: "known", rev: 5, read: 1, patch: { config: { mcp: true } } });
    expect(current.config).toEqual({ mcp: true });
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
    const set = fold([{ kind: "config", values: { mcp: false } }], EMPTY, 9);
    const fresh = reduce(set, { type: "fresh" });
    const read = reduce(fresh, { type: "known", rev: 0, read: 1, patch: { config: { mcp: true } } });
    expect(read.config).toEqual({ mcp: true });
  });
});

describe("errorCount", () => {
  it("counts the lines logged as errors", () => {
    const state = fold([log("a"), log("b", "ERROR"), log("c", "ERROR")]);
    expect(errorCount(state.logs)).toBe(2);
  });
});
