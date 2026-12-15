import { describe, expect, it } from "vitest";
import {
  DEMO,
  actionOf,
  caption,
  cardPhase,
  crashOutput,
  endNote,
  liveRun,
  missingNote,
  missingTool,
  phaseOf,
  previewSrc,
  restartable,
  sameRun,
} from "./play";

describe("previewSrc", () => {
  it("shows the demo's PNG, and nothing when it has none", () => {
    expect(previewSrc({ png: "iVBORw0KGgo=" })).toBe("data:image/png;base64,iVBORw0KGgo=");
    expect(previewSrc({ png: null })).toBeNull();
  });
});

describe("missingTool", () => {
  it("names the component a refused open lacks", () => {
    expect(missingTool({ ok: false, error: "no dxc", code: "missing_tool", component: "dxc" })).toBe("dxc");
    expect(missingTool({ ok: false, error: "no window" })).toBeNull();
    expect(missingTool({ ok: false, error: "odd", code: "missing_tool" })).toBeNull();
  });

  it("says which tool is missing, and that it installs", () => {
    expect(missingNote("dxc", false)).toBe("The shader compiler isn't installed");
    expect(missingNote("dxc", true)).toBe("Installing the shader compiler");
    expect(missingNote("tint", false)).toBe("The WebGPU shader translator isn't installed");
  });
});

describe("phaseOf", () => {
  it("follows the call in flight over the session", () => {
    expect(phaseOf({ open: false }, "open")).toBe("starting");
    expect(phaseOf({ open: true }, "close")).toBe("stopping");
  });

  it("follows the session once nothing is in flight", () => {
    expect(phaseOf(null, null)).toBe("waiting");
    expect(phaseOf({ open: true }, null)).toBe("running");
    expect(phaseOf({ open: false }, null)).toBe("ready");
  });

  it("follows where the server says the session stands", () => {
    expect(phaseOf({ open: true, state: "starting" }, null)).toBe("starting");
    expect(phaseOf({ open: true, state: "running" }, null)).toBe("running");
    expect(phaseOf({ open: true, state: "not_responding" }, null)).toBe("not_responding");
    expect(phaseOf({ open: true, state: "stopping" }, null)).toBe("stopping");
    expect(phaseOf({ open: false, state: "ended" }, null)).toBe("ready");
    expect(phaseOf({ open: false, state: "crashed" }, null)).toBe("crashed");
    expect(phaseOf({ open: true, state: "not_responding" }, "close")).toBe("stopping");
  });
});

describe("restartable", () => {
  it("offers a restart while the session runs and nothing is in flight", () => {
    expect(restartable("running", null)).toBe(true);
    expect(restartable("running", "close")).toBe(false);
    expect(restartable("starting", "open")).toBe(false);
  });

  it("offers none while the session stops answering, stops, or is over", () => {
    for (const phase of ["not_responding", "stopping", "ready", "crashed", "waiting"] as const) {
      expect(restartable(phase, null)).toBe(false);
    }
  });
});

describe("liveRun", () => {
  it("names the demo's card and how the session runs", () => {
    expect(liveRun({ open: true, demo: true, project: "/kept/demo", bench: true })).toEqual({
      id: DEMO.id,
      mode: "bench",
    });
    expect(liveRun({ open: true, demo: true, play: true })).toEqual({ id: DEMO.id, mode: "play" });
  });

  it("names no card for a session on anything else", () => {
    expect(liveRun({ open: true, project: "/work/arena", play: true })).toBeNull();
    expect(liveRun({ open: true })).toBeNull();
  });
});

describe("sameRun", () => {
  it("tells runs apart by card and by mode", () => {
    const play = { id: DEMO.id, mode: "play" } as const;
    expect(sameRun(play, { ...play })).toBe(true);
    expect(sameRun(play, { ...play, mode: "bench" })).toBe(false);
    expect(sameRun(play, null)).toBe(false);
    expect(sameRun(null, null)).toBe(true);
  });
});

describe("cardPhase", () => {
  it("gives the session's phase to the card it is on", () => {
    expect(cardPhase("demo", "demo", "running")).toBe("running");
    expect(cardPhase("demo", "demo", "starting")).toBe("starting");
  });

  it("leaves every other card ready, or waiting with the server", () => {
    expect(cardPhase("arena", "demo", "running")).toBe("ready");
    expect(cardPhase("arena", null, "ready")).toBe("ready");
    expect(cardPhase("arena", "demo", "waiting")).toBe("waiting");
  });
});

describe("actionOf", () => {
  it("offers both buttons on a ready card and neither while the server is away", () => {
    expect(actionOf("play", "ready", "bench")).toEqual({ label: "Play", enabled: true, busy: false, stops: false });
    expect(actionOf("bench", "ready", "play").label).toBe("Bench");
    expect(actionOf("play", "waiting", "play").enabled).toBe(false);
  });

  it("has the button that started the session follow it and stop it", () => {
    expect(actionOf("bench", "starting", "bench")).toEqual({
      label: "Starting",
      enabled: false,
      busy: true,
      stops: false,
    });
    expect(actionOf("bench", "running", "bench")).toEqual({ label: "Stop", enabled: true, busy: false, stops: true });
    expect(actionOf("play", "stopping", "play")).toMatchObject({ label: "Stopping", enabled: false, busy: true });
  });

  it("keeps the stop on a session that stopped answering, and plays again once one crashed", () => {
    expect(actionOf("play", "not_responding", "play")).toMatchObject({ label: "Stop", enabled: true, stops: true });
    expect(actionOf("bench", "crashed", "play")).toMatchObject({ label: "Bench", enabled: true, stops: false });
  });

  it("holds the other button back until the session is over", () => {
    for (const phase of ["starting", "running", "not_responding", "stopping"] as const) {
      expect(actionOf("play", phase, "bench")).toEqual({ label: "Play", enabled: false, busy: false, stops: false });
    }
  });
});

describe("endNote", () => {
  it("says how a session ended by itself", () => {
    const ended = "the window was closed; the session has ended, call session-open to start another";
    expect(endNote({ open: false, ended })).toBe("The window was closed");
    expect(endNote({ open: false, end: "the app shut down" })).toBe("The app shut down");
  });

  it("says a benchmark that ran to its end finished", () => {
    const ended = "the benchmark finished; the session has ended, call session-open to start another";
    expect(endNote({ open: false, ended })).toBe("The benchmark finished");
    expect(caption("ready", { open: false, ended })).toBe("The benchmark finished");
  });

  it("says nothing of one that was closed, is open, or never ran", () => {
    expect(endNote({ open: false, end: "closed" })).toBeNull();
    expect(endNote({ open: true })).toBeNull();
    expect(endNote({ open: false })).toBeNull();
    expect(endNote(null)).toBeNull();
  });
});

describe("caption", () => {
  it("tells a benchmark from a session a person plays and one a client steps", () => {
    expect(caption("running", { open: true, play: true, bench: true })).toBe("Benchmarking");
    expect(caption("running", { open: true, play: true })).toBe("Playing");
    expect(caption("running", { open: true })).toBe("Open, drawing when a client asks");
  });

  it("says a session stopped answering, and why one crashed", () => {
    expect(caption("not_responding", { open: true, state: "not_responding" })).toBe("Not responding");
    const ended = "the app crashed: exited with code 101 (a panic); the session has ended, call session-open to start another";
    expect(caption("crashed", { open: false, state: "crashed", ended })).toBe(
      "The app crashed: exited with code 101 (a panic)",
    );
  });

  it("carries how the last session ended", () => {
    expect(caption("ready", { open: false, end: "the app shut down" })).toBe("The app shut down");
    expect(caption("ready", { open: false })).toBe("Ready");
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
