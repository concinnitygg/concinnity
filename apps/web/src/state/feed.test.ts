import { describe, expect, it } from "vitest";
import { EMPTY, MAX_LOGS, reduce, reloads, type FeedEvent, type FeedState } from "./feed";

function fold(events: FeedEvent[], state: FeedState = EMPTY): FeedState {
  return events.reduce((s, event) => reduce(s, { type: "event", event }), state);
}

const call = (id: number, name = "state"): FeedEvent => ({
  kind: "call",
  id,
  source: "mcp",
  name,
  arguments: {},
  at: 1,
});

const log = (message: string, target = "concinnity"): FeedEvent => ({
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

describe("reloads", () => {
  it("are the lines a hot reload wrote", () => {
    const state = fold([log("a"), log("swapped", "concinnity_cli::hot_reload::shader")]);
    expect(reloads(state.logs).map((l) => l.message)).toEqual(["swapped"]);
  });
});
