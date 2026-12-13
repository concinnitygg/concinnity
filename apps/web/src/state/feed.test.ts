import { describe, expect, it } from "vitest";
import { EMPTY, MAX_LOGS, reduce, reloads, type EventBody, type FeedState } from "./feed";

// `events` folded in, numbered from `first`.
function fold(events: EventBody[], state: FeedState = EMPTY, first = 1): FeedState {
  return events.reduce(
    (s, event, n) => reduce(s, { type: "event", event: { seq: first + n, ...event } }),
    state,
  );
}

const call = (id: number, name = "state"): EventBody => ({
  kind: "call",
  id,
  source: "mcp",
  name,
  arguments: {},
  at: 1,
});

const log = (message: string, target = "concinnity"): EventBody => ({
  kind: "log",
  level: "WARN",
  target,
  message,
  at: 1,
});

describe("reduce", () => {
  it("pairs each answer with its call", () => {
    const state = fold([
      call(1),
      call(2, "session-step"),
      { kind: "answer", id: 1, ok: false, reply: { ok: false, error: "no session" }, ms: 3 },
      { kind: "answer", id: 9, ok: true, reply: {}, ms: 1 },
    ]);
    expect(state.calls.map((c) => [c.id, c.answer?.ok])).toEqual([
      [1, false],
      [2, undefined],
    ]);
  });

  it("keeps the most recent log lines, each with its own number", () => {
    const lines = Array.from({ length: MAX_LOGS + 2 }, (_, n) => log(`line ${n}`));
    const state = fold(lines);
    expect(state.logs).toHaveLength(MAX_LOGS);
    expect(state.logs[0].message).toBe("line 2");
    expect(new Set(state.logs.map((l) => l.seq)).size).toBe(MAX_LOGS);
  });

  it("counts a client's greetings once per name and version", () => {
    const state = fold([
      { kind: "client", name: "claude-code", version: "2", at: 1 },
      { kind: "client", name: "claude-code", version: "2", at: 5 },
      { kind: "client", name: "other", version: "", at: 6 },
    ]);
    expect(state.clients.map((c) => [c.name, c.first, c.last, c.greetings])).toEqual([
      ["claude-code", 1, 5, 2],
      ["other", 6, 6, 1],
    ]);
  });

  it("follows the session, config and projects, and a fresh link forgets the replayed lists", () => {
    const state = fold([
      call(1),
      log("x"),
      { kind: "session", status: { open: true, world: "app.jsonl" } },
      { kind: "config", values: { mcp: false } },
      { kind: "projects", folders: ["/work/arena"] },
    ]);
    const fresh = reduce(state, { type: "fresh" });
    expect(fresh.calls).toEqual([]);
    expect(fresh.logs).toEqual([]);
    expect(fresh.session?.world).toBe("app.jsonl");
    expect(fresh.config).toEqual({ mcp: false });
    expect(fresh.projects).toEqual(["/work/arena"]);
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

describe("reloads", () => {
  it("are the lines a hot reload wrote", () => {
    const state = fold([log("a"), log("swapped", "concinnity_cli::hot_reload::shader")]);
    expect(reloads(state.logs).map((l) => l.message)).toEqual(["swapped"]);
  });
});
