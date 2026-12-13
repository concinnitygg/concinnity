import { describe, expect, it } from "vitest";
import { caption, endNote, phaseOf } from "./play";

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
});

describe("endNote", () => {
  it("says how a session ended by itself", () => {
    const ended = "the window was closed; the session has ended, call session-open to start another";
    expect(endNote({ open: false, ended })).toBe("The window was closed");
    expect(endNote({ open: false, end: "the app shut down" })).toBe("The app shut down");
  });

  it("says nothing of one that was closed, is open, or never ran", () => {
    expect(endNote({ open: false, end: "closed" })).toBeNull();
    expect(endNote({ open: true })).toBeNull();
    expect(endNote({ open: false })).toBeNull();
    expect(endNote(null)).toBeNull();
  });
});

describe("caption", () => {
  it("tells a session a person plays from one a client steps", () => {
    expect(caption("running", { open: true, play: true })).toBe("Playing");
    expect(caption("running", { open: true })).toBe("Open, drawing when a client asks");
  });

  it("carries how the last session ended", () => {
    expect(caption("ready", { open: false, end: "the app shut down" })).toBe("The app shut down");
    expect(caption("ready", { open: false })).toBe("Ready");
  });
});
