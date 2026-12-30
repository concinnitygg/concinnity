import { describe, expect, it } from "vitest";
import type { RunView } from "./agent";
import {
  answerWait,
  appOf,
  appsRev,
  caption,
  captureOf,
  endNote,
  missingNote,
  missingTool,
  onOf,
  opens,
  phaseOf,
  placesKey,
  reportsOn,
  sessionName,
  startBlocked,
  workOf,
  type App,
} from "./apps";

const app = (name: string, file: string): App => ({ name, file, preview: null });
const ARENA = app("Arena", "arena.jsonl");
const GARDEN = app("Garden", "garden.jsonl");
const APPS = [GARDEN, ARENA];

describe("opens", () => {
  it("names an application, or its file when another shares the name", () => {
    expect(opens(ARENA, APPS)).toEqual({ app: "Arena" });
    const copy = app("Arena", "copy.jsonl");
    expect(opens(copy, [...APPS, copy])).toEqual({ file: "copy.jsonl" });
  });
});

describe("appOf", () => {
  const on = (asked: object) => appOf({ open: true, project: "/work", ...asked }, "/work", APPS);

  it("finds the card of what the session was asked to run, open or ended", () => {
    expect(on({ app: "Arena", file: null })).toBe("arena.jsonl");
    expect(on({ app: null, file: "garden.jsonl" })).toBe("garden.jsonl");
    expect(on({ open: false, app: "Garden" })).toBe("garden.jsonl");
  });

  it("takes an open that named none to be on the only application", () => {
    expect(appOf({ open: true, project: "/work" }, "/work", [ARENA])).toBe("arena.jsonl");
    expect(on({})).toBeNull();
  });

  it("finds none for another folder, a preview, the demo or an agent's look", () => {
    expect(on({ project: "/other", app: "Arena" })).toBeNull();
    expect(on({ file: "/home/me/.concinnity/projects/work-0123456789ab/preview/lamps.jsonl" })).toBeNull();
    expect(on({ demo: true, app: "Arena" })).toBeNull();
    expect(on({ look: true, file: "arena.jsonl" })).toBeNull();
    expect(appOf(null, "/work", APPS)).toBeNull();
  });
});

describe("reportsOn", () => {
  const on = (session: object, file: string, prompting = false) =>
    reportsOn({ open: true, project: "/work", ...session }, "/work", APPS, file, prompting);

  it("is for the page of the application the session runs or last ran alone", () => {
    for (const open of [true, false]) {
      expect(on({ open, app: "Arena" }, ARENA.file)).toBe(true);
      expect(on({ open, app: "Arena" }, GARDEN.file, true)).toBe(false);
    }
    expect(on({ project: "/other", app: "Arena" }, ARENA.file)).toBe(false);
  });

  it("is for the prompt's own application while its agent looks", () => {
    expect(on({ look: true }, ARENA.file, true)).toBe(true);
    expect(on({ look: true }, ARENA.file)).toBe(false);
    expect(on({ look: true, open: false }, ARENA.file, true)).toBe(false);
  });
});

describe("onOf", () => {
  const session = { open: true, project: "/work", app: "Arena" };

  it("puts what is being started before what the session runs", () => {
    expect(onOf(null, session, "/work", APPS)).toBe("arena.jsonl");
    expect(onOf({ folder: "/work", file: "garden.jsonl" }, session, "/work", APPS)).toBe("garden.jsonl");
    expect(onOf({ folder: "/other", file: "garden.jsonl" }, session, "/work", APPS)).toBeNull();
  });
});

describe("captureOf", () => {
  const playing = { open: true, play: true, pid: 7 };

  it("takes a picture from a session that plays an application with no preview", () => {
    expect(captureOf(ARENA, "running", playing)).toBe(7);
    expect(captureOf({ ...ARENA, preview: "captured" }, "running", playing)).toBe(7);
  });

  it("takes none of one that names a preview, before it plays, or of a benchmark", () => {
    expect(captureOf({ ...ARENA, preview: "named" }, "running", playing)).toBeNull();
    expect(captureOf(ARENA, "starting", playing)).toBeNull();
    expect(captureOf(ARENA, "not_responding", playing)).toBeNull();
    expect(captureOf(ARENA, "running", { ...playing, play: false })).toBeNull();
    expect(captureOf(ARENA, "running", { ...playing, bench: true })).toBeNull();
    expect(captureOf(ARENA, "running", null)).toBeNull();
  });
});

describe("phaseOf", () => {
  it("follows the call in flight over the session", () => {
    expect(phaseOf({ open: false }, "open")).toBe("starting");
    expect(phaseOf({ open: true, state: "not_responding" }, "close")).toBe("stopping");
  });

  it("follows where the server says the session stands", () => {
    expect(phaseOf(null, null)).toBe("waiting");
    expect(phaseOf({ open: true }, null)).toBe("running");
    expect(phaseOf({ open: true, state: "stopping" }, null)).toBe("stopping");
    expect(phaseOf({ open: false, state: "ended" }, null)).toBe("ready");
    expect(phaseOf({ open: false, state: "crashed" }, null)).toBe("crashed");
  });
});

describe("startBlocked", () => {
  it("holds every card while a session is open or a call is in flight", () => {
    expect(startBlocked({ open: false }, null)).toBeNull();
    expect(startBlocked({ open: true, app: "Arena" }, null)).toBe("Arena is open. Stop it first.");
    expect(startBlocked({ open: true, look: true }, null)).toMatch(/agent is looking/);
    expect(startBlocked({ open: false }, "open")).toMatch(/starting/);
    expect(startBlocked(null, null)).toMatch(/Waiting/);
  });
});

describe("sessionName", () => {
  it("names what the session runs", () => {
    expect(sessionName({ open: true, app: "Arena", project: "/work" })).toBe("Arena");
    expect(sessionName({ open: true, file: "assets/areas/lamps.jsonl", project: "/work" })).toBe("lamps.jsonl");
    expect(sessionName({ open: true, project: "/work" })).toBe("work");
    expect(sessionName({ open: true, demo: true, project: "/kept/demo" })).toBe("Demo");
  });
});

describe("caption", () => {
  it("tells a benchmark from a session a person plays and one a client steps", () => {
    expect(caption("running", { open: true, play: true, bench: true })).toBe("Benchmarking");
    expect(caption("running", { open: true, play: true })).toBe("Playing");
    expect(caption("running", { open: true })).toBe("Open, drawing when a client asks");
  });

  it("says how a session ended by itself, and nothing of one that was closed", () => {
    const ended = "the benchmark finished; the session has ended, call session-open to start another";
    expect(caption("ready", { open: false, ended })).toBe("The benchmark finished");
    expect(caption("crashed", { open: false, end: "the app crashed: killed" })).toBe("The app crashed: killed");
    expect(endNote({ open: false, end: "closed" })).toBeNull();
    expect(caption("ready", null)).toBeNull();
  });
});

describe("missingTool", () => {
  it("names the component a refused open lacks", () => {
    expect(missingTool({ ok: false, error: "no dxc", code: "missing_tool", component: "dxc" })).toBe("dxc");
    expect(missingTool({ ok: false, error: "no window" })).toBeNull();
  });

  it("says which tool is missing, and that it installs", () => {
    expect(missingNote("dxc", false)).toBe("The shader compiler isn't installed");
    expect(missingNote("tint", true)).toBe("Installing the WebGPU shader translator");
  });
});

describe("appsRev", () => {
  it("changes as a run starts an application, writes files, ends or is undone, and not with its other news", () => {
    const run = { id: "1", folder: "/work", state: "running", ended: null, files: [], rev: 1 } as unknown as RunView;
    const rev = (change: object) => appsRev({ a: { ...run, ...change } as RunView });
    expect(rev({ rev: 2 })).toBe(rev({}));
    expect(rev({ state: "done" })).not.toBe(rev({}));
    expect(rev({ app: "pong.jsonl" })).not.toBe(rev({}));
    // An unused application goes between a run's last state and its end.
    expect(rev({ state: "failed", ended: 2 })).not.toBe(rev({ state: "failed" }));
    expect(rev({ files: [{ path: "app.jsonl" }] })).not.toBe(rev({}));
  });
});

describe("placesKey", () => {
  it("changes as an application goes to the archive, and not with its name", () => {
    expect(placesKey([], [ARENA])).not.toBe(placesKey([ARENA], []));
    expect(placesKey([{ ...ARENA, name: "Other" }], [])).toBe(placesKey([ARENA], []));
  });
});

// What a run has while its planner asks something.
const ASKS = { state: "asking", asker: "1.plan", planner: { id: "1.plan", asked: { question: "Which?" } } };

describe("answerWait", () => {
  const wait = (change: object, file: string | null) =>
    answerWait({ a: { id: "1", folder: "/work", ...ASKS, ...change } as unknown as RunView }, "/work", APPS, file);

  it("names the application whose agent asks, but on its own page", () => {
    expect(wait({ app: ARENA.file }, GARDEN.file)).toBe("Arena needs your answer");
    expect(wait({ app: ARENA.file }, null)).toBe("Arena needs your answer");
    expect(wait({ app: ARENA.file }, ARENA.file)).toBeNull();
    expect(wait({ app: ARENA.file, folder: "/other" }, ARENA.file)).toMatch(/another project/);
    expect(wait({ new: true }, ARENA.file)).toBe("Your new app needs your answer");
  });

  it("is none while no agent asks", () => {
    expect(wait({ app: ARENA.file, state: "working", asker: undefined }, GARDEN.file)).toBeNull();
  });
});

describe("workOf", () => {
  const run = (change: object) =>
    ({ id: "1", folder: "/work", state: "working", files: [{ path: "arena.jsonl" }], ...change }) as unknown as RunView;

  it("marks what an open session runs and what a live prompt has changed", () => {
    const session = { open: true, project: "/work", app: "Garden" };
    const work = workOf(session, { a: run({ files: [{ path: "arena.jsonl" }, { path: "notes.md" }] }) }, "/work", APPS);
    expect([...work]).toEqual([
      [ARENA.file, "changing"],
      [GARDEN.file, "running"],
    ]);
  });

  it("marks what a live prompt is about before it has changed a file", () => {
    const work = workOf(null, { a: run({ app: ARENA.file, files: [] }) }, "/work", APPS);
    expect([...work]).toEqual([[ARENA.file, "changing"]]);
  });

  it("marks what a running task has written beside what the prompt is about", () => {
    const work = workOf(null, { a: run({ app: ARENA.file, files: [], changing: [GARDEN.file] }) }, "/work", APPS);
    expect([...work.keys()].sort()).toEqual([ARENA.file, GARDEN.file]);
  });

  it("marks what a prompt waits for an answer about, before that it runs", () => {
    const session = { open: true, project: "/work", app: "Arena" };
    const work = workOf(session, { a: run({ app: ARENA.file, ...ASKS }) }, "/work", APPS);
    expect([...work]).toEqual([[ARENA.file, "asking"]]);
  });

  it("leaves out an area's file of an application's name", () => {
    const runs = { a: run({ files: [{ path: "assets/areas/arena/arena.jsonl" }] }) };
    expect(workOf(null, runs, "/work", APPS).size).toBe(0);
  });

  it("leaves out an ended session, a finished prompt and another folder's", () => {
    const ended = { open: false, project: "/work", app: "Garden" };
    const runs = { a: run({ state: "done" }), b: run({ id: "2", folder: "/other" }) };
    expect(workOf(ended, runs, "/work", APPS).size).toBe(0);
  });
});
