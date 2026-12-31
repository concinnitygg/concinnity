import { describe, expect, it } from "vitest";
import type { RunState, RunView, TaskView } from "./agent";
import { neediest, signalOf, signalsOf, signalText, type Signal } from "./signal";

const task = (id: string, state: RunState, issue?: boolean): TaskView => ({
  id,
  title: id,
  state,
  rev: 1,
  steps: [],
  said: null,
  asked: issue === undefined ? null : { question: "Which one?", choices: [], issue },
  spend: { tokens: 0 },
  summary: null,
  decisions: [],
  files: [],
  error: null,
  elsewhere: [],
  elsewhere_count: 0,
});

const run = (state: RunState, tasks: TaskView[] = [], asker?: string): RunView => ({
  id: "1",
  folder: "/work/arena",
  prompt: "add a lamp",
  state,
  rev: 1,
  started: 1,
  ended: null,
  tasks,
  asker,
  spend: { tokens: 0 },
  summary: null,
  decisions: [],
  files: [],
  error: null,
  undoable: false,
  elsewhere: [],
  elsewhere_count: 0,
});

describe("signalOf", () => {
  it("says a run going on works until an agent asks", () => {
    expect(signalOf(run("working", [task("1.1", "working")]), [])).toBe("working");
    expect(signalOf(run("working", [task("1.1", "working"), task("1.2", "asking", false)], "1.2"), [])).toBe("question");
  });

  it("goes by the question the page shows", () => {
    const tasks = [task("1.1", "asking", false), task("1.2", "asking", true)];
    expect(signalOf(run("asking", tasks, "1.1"), [])).toBe("question");
    expect(signalOf(run("asking", tasks, "1.2"), [])).toBe("issue");
  });

  it("says a run failed until that was seen, and nothing of any other that ended", () => {
    expect(signalOf(run("failed"), ["2"])).toBe("failed");
    expect(signalOf(run("failed"), ["1"])).toBe(null);
    for (const state of ["done", "stopped", "undone"] as const) expect(signalOf(run(state), [])).toBe(null);
  });
});

describe("signalText", () => {
  it("counts the tasks an issue holds back", () => {
    const held = (n: number) =>
      signalText(run("asking", [task("a", "asking", true), ...Array.from({ length: n }, (_, i) => task(`${i}`, "pending"))], "a"), "issue");
    expect(held(0)).toBe("There's an issue with your request");
    expect(held(1)).toBe("There's an issue with your request. 1 task waits for your answer");
    expect(held(2)).toBe("There's an issue with your request. 2 tasks wait for your answer");
  });
});

describe("signalsOf", () => {
  it("gives each application the signal of its own latest prompt", () => {
    const app = (name: string) => ({ name, file: `${name}.jsonl`, preview: null });
    const about = (file: string, state: RunState, id: string) => ({ ...run(state), app: file, id });
    const runs = [about("a.jsonl", "working", "3"), about("b.jsonl", "failed", "2"), about("a.jsonl", "failed", "1")];
    const signals = (seen: string[]) =>
      [...signalsOf([app("a"), app("b"), app("c")], runs, seen)].map(([file, { signal }]) => [file, signal]);
    expect(signals([])).toEqual([
      ["a.jsonl", "working"],
      ["b.jsonl", "failed"],
    ]);
    expect(signals(["2"])).toEqual([["a.jsonl", "working"]]);
  });
});

describe("neediest", () => {
  it("picks what holds up the most, and the first of two alike", () => {
    const one = (name: string, signal: Signal) => ({ name, signal, says: "" });
    const all = [one("a", "working"), one("b", "failed"), one("c", "question"), one("d", "issue"), one("e", "issue")];
    expect([5, 3, 2, 1].map((n) => neediest(all.slice(0, n))?.name)).toEqual(["d", "c", "b", "a"]);
    expect(neediest([])).toBeNull();
  });
});
