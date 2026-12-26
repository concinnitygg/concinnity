import { describe, expect, it } from "vitest";
import type { RunState, RunView, TaskView } from "./agent";
import { crewOf, headline, plannedText, seated, sentText } from "./crew";

const task = (id: string, state: RunState, plan = 1): TaskView => ({
  id,
  title: id,
  plan,
  state,
  rev: 1,
  steps: [],
  said: null,
  asked: null,
  spend: { tokens: 0 },
  summary: null,
  decisions: [],
  files: [],
  error: null,
  claim: { areas: [], files: [] },
  elsewhere: [],
  elsewhere_count: 0,
});

const run = (state: RunState, planner: RunState, tasks: TaskView[]): RunView => ({
  id: "1",
  folder: "/work/arena",
  prompt: "add a lamp",
  state,
  rev: 1,
  started: 1,
  ended: null,
  coordinator: task("1", "done"),
  planner: task("1.plan", planner),
  tasks,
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

// The ids of each part of the run's crew, and what is said of it.
const read = (view: RunView) => {
  const crew = crewOf(view);
  const ids = (tasks: TaskView[]) => tasks.map((one) => one.id).join(" ");
  return {
    lead: crew.lead?.id ?? null,
    cards: ids(crew.cards),
    waiting: ids(crew.waiting),
    over: ids(crew.over),
    ...headline(view, crew),
  };
};

describe("a run's crew", () => {
  it("is the planner alone until there are tasks", () => {
    expect(read(run("planning", "working", []))).toMatchObject({ lead: "1.plan", cards: "", says: "Planning the work" });
    expect(read(run("asking", "asking", [])).says).toBe("Waiting for your answer");
  });

  it("has a card for each agent at work alone, and counts those not waiting on the person", () => {
    const tasks = [task("a", "done"), task("b", "working"), task("c", "asking"), task("d", "pending")];
    expect(read(run("asking", "done", tasks))).toEqual({
      lead: null,
      cards: "b c",
      waiting: "d",
      over: "a",
      says: "1 agent working",
      rest: "1 of 4 tasks done",
    });
    expect(read(run("asking", "done", [tasks[2]])).says).toBe("Waiting for your answer");
  });

  it("says the tokens all the agents have used", () => {
    const spent = { ...run("working", "done", [task("a", "working")]), spend: { tokens: 12_400 } };
    expect(read(spent).rest).toBe("0 of 1 task done \u00b7 12.4k tokens");
  });

  it("keeps a failed task's card until the rest is planned again, and then makes up for it", () => {
    const failed = [task("a", "done"), task("b", "failed"), task("c", "skipped")];
    expect(read(run("working", "done", [...failed, task("d", "working")]))).toMatchObject({
      cards: "b d",
      over: "a",
      rest: "1 of 3 tasks done, 1 didn't work",
    });
    expect(read(run("planning", "working", failed))).toMatchObject({ cards: "", over: "a b", says: "Planning again" });
    expect(read(run("working", "done", [...failed, task("e", "working", 2)]))).toMatchObject({
      cards: "e",
      over: "a b",
      rest: "1 of 2 tasks done",
    });
  });
});

describe("the coordinator", () => {
  const reading = (coordinator: RunState): RunView => ({
    ...run("planning", "done", []),
    coordinator: task("1", coordinator),
    planner: null,
  });

  it("leads until it sends the prompt on", () => {
    expect(read(reading("working"))).toMatchObject({ lead: "1", says: "Reading your message" });
    expect(read(reading("asking")).says).toBe("Waiting for your answer");
    expect(read({ ...reading("done"), planner: task("1.plan", "working") })).toMatchObject({
      lead: "1.plan",
      says: "Planning the work",
    });
  });

  it("says where it sent the prompt", () => {
    const fix: TaskView = { ...task("1.1", "working"), fix: "sent" };
    expect(sentText({ ...reading("done"), tasks: [fix] })).toBe("Sent a small fix to a worker");
    expect(sentText(reading("done"))).toBe("Sent it to the planner");
  });

  it("plans the work after a handed fix, and plans again after one that failed", () => {
    const after = (fix: TaskView) => read({ ...run("planning", "working", [fix]) }).says;
    expect(after({ ...task("1.1", "failed"), fix: "handed" })).toBe("Planning the work");
    expect(after({ ...task("1.1", "failed"), fix: "sent" })).toBe("Planning again");
  });

  it("never counts a fix handed to the planner, which plans in its place", () => {
    const handed: TaskView = { ...task("1.1", "failed"), fix: "handed" };
    const view = { ...run("working", "done", [handed, task("1.2", "working", 2)]) };
    expect(read(view)).toMatchObject({ cards: "1.2", over: "1.1", rest: "0 of 1 task done" });
    expect(plannedText(crewOf(view))).toBe("Planned 1 task");
  });
});

describe("plannedText", () => {
  const planned = (tasks: TaskView[]) => plannedText(crewOf(run("working", "done", tasks)));

  it("counts the plan's own tasks", () => {
    const polish = { ...task("p", "pending"), polish: true };
    expect(planned([task("a", "working")])).toBe("Planned 1 task");
    expect(planned([task("a", "done"), task("b", "skipped"), task("c", "done"), polish])).toBe("Planned 2 tasks");
  });

  it("leaves out a failed task that a later plan makes up for", () => {
    const failed = [task("a", "done"), task("b", "failed"), task("c", "skipped")];
    expect(planned(failed)).toBe("Planned 2 tasks");
    expect(planned([...failed, task("d", "working", 2), task("e", "pending", 2)])).toBe("Planned 3 tasks");
  });
});

describe("seated", () => {
  it("has no place before a task takes it, and keeps one left free for the next", () => {
    expect(seated([], [], 4)).toEqual([]);
    expect(seated([], ["a"], 4)).toEqual(["a"]);
    expect(seated(["a", "b", "c"], ["a"], 4)).toEqual(["a", null, null]);
  });

  it("keeps each card in its place and gives a freed one to the next", () => {
    const two = seated([], ["a", "b"], 2);
    expect(two).toEqual(["a", "b"]);
    expect(seated(two, ["a", "b"], 2)).toBe(two);
    expect(seated(two, ["b"], 2)).toEqual([null, "b"]);
    expect(seated(two, ["b", "c"], 2)).toEqual(["c", "b"]);
  });

  it("makes room past the places, and takes it away once it is free", () => {
    expect(seated(["a"], ["a", "b"], 1)).toEqual(["a", "b"]);
    expect(seated(["a", "b"], ["a"], 1)).toEqual(["a"]);
  });

  it("drops the free places past those there are, the last ones first", () => {
    expect(seated(["a", "b", "c", "d", "e", "f"], ["b", "d", "f"], 4)).toEqual([null, "b", "d", "f"]);
    expect(seated(["a", "b", "c", "d"], ["b", "d"], 2)).toEqual(["b", "d"]);
  });
});
