import { describe, expect, it } from "vitest";
import { blocked, foldRuns, isLive, resultLine, runsOf, spendText, SUMMARY_CHARS, worthShowing, type AgentStatus, type RunView } from "./agent";

const run = (id: string, rev: number, more: Partial<RunView> = {}): RunView => ({
  id,
  folder: "/work/arena",
  prompt: "add a lamp",
  state: "working",
  rev,
  started: Number(id),
  ended: null,
  steps: [],
  said: null,
  asked: null,
  spend: { usd: 0, estimate: false },
  summary: null,
  decisions: [],
  files: [],
  others: [],
  error: null,
  undoable: false,
  ...more,
});

const found: AgentStatus = { found: { path: "/bin/claude", version: "2.1.0" }, login: { state: "in", method: "claude.ai" } };

describe("foldRuns", () => {
  it("takes a newer revision and keeps the same object when nothing is newer", () => {
    const runs = foldRuns({}, [run("1", 2)]);
    expect(foldRuns(runs, [run("1", 1, { state: "done" })])).toBe(runs);
    expect(foldRuns(runs, [run("1", 2, { state: "done" })])).toBe(runs);
    expect(foldRuns(runs, [run("1", 3, { state: "done" })])["1"].state).toBe("done");
  });
});

describe("runsOf", () => {
  it("lists a folder's runs, newest first", () => {
    const runs = foldRuns({}, [run("1", 1), run("3", 1), run("2", 1, { folder: "/work/other" })]);
    expect(runsOf(runs, "/work/arena").map((r) => r.id)).toEqual(["3", "1"]);
    expect(runsOf(runs, null)).toHaveLength(3);
  });
});

describe("states", () => {
  it("marks the live states", () => {
    expect(["starting", "working", "asking", "checking"].every((s) => isLive(s as RunView["state"]))).toBe(true);
    expect(isLive("done") || isLive("undone")).toBe(false);
  });
});

describe("worthShowing", () => {
  it("hides a run the user stopped or undid unless it left changes to undo", () => {
    expect(worthShowing(run("1", 1, { state: "stopped" }))).toBe(false);
    expect(worthShowing(run("1", 1, { state: "undone" }))).toBe(false);
    expect(worthShowing(run("1", 1, { state: "stopped", undoable: true }))).toBe(true);
    expect(worthShowing(run("1", 1, { state: "done" })) && worthShowing(run("1", 1))).toBe(true);
  });
});

describe("resultLine", () => {
  it("says how a run ended, what it changed and cost, and its summary cut to fit", () => {
    const files = [
      { path: "app.jsonl", change: "changed" as const },
      { path: "hall.jsonl", change: "added" as const },
    ];
    const done = run("1", 5, {
      state: "done",
      files,
      spend: { usd: 0.126, estimate: true },
      summary: "Added a hall\n  with two lamps.",
    });
    expect(resultLine(done)).toBe("Done \u00b7 2 files changed \u00b7 about $0.13 \u00b7 Added a hall with two lamps.");
    const long = resultLine(run("2", 5, { state: "failed", summary: "x", error: "y".repeat(400) }));
    expect(long).toBe(`Failed \u00b7 ${"y".repeat(SUMMARY_CHARS - 3)}...`);
    const stopped = run("3", 5, { state: "stopped", files: files.slice(1), undoable: true });
    expect(resultLine(stopped)).toBe("1 file changed");
  });
});

describe("spendText", () => {
  it("rounds, floors small amounts and marks an estimate", () => {
    expect(spendText({ usd: 0, estimate: false })).toBe("");
    expect(spendText({ usd: 0.004, estimate: false })).toBe("<$0.01");
    expect(spendText({ usd: 0.126, estimate: true })).toBe("about $0.13");
  });
});

describe("blocked", () => {
  it("says why no prompt can go, and nothing when one can", () => {
    expect(blocked(null, false)).toMatch(/Looking/);
    expect(blocked({ found: null, login: null }, false)).toMatch(/not found/);
    expect(blocked({ ...found, login: { state: "out" } }, false)).toMatch(/not signed in/);
    expect(blocked(found, true)).toMatch(/running/);
    expect(blocked(found, false)).toBeNull();
    expect(blocked({ ...found, login: { state: "unknown", why: "?" } }, false)).toBeNull();
  });
});
