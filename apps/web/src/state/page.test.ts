import { describe, expect, it } from "vitest";
import type { RunView } from "./agent";
import type { App } from "./apps";
import { pageOf, type PageRead } from "./page";
import { HOME, NEW, appPath, homePath, newPath } from "./routes";

const ARENA: App = { name: "Arena", file: "arena.jsonl", preview: null };
const AT_ARENA = appPath("a1", ARENA.file);

// The page of a folder that holds one application, everything read.
const page = (more: Partial<PageRead> = {}) =>
  pageOf({
    at: HOME,
    covering: false,
    folder: "a1",
    folders: true,
    homeless: false,
    apps: [ARENA],
    had: [ARENA.file],
    known: true,
    tried: true,
    runs: [],
    runsKnown: true,
    runsTried: true,
    runsCurrent: true,
    ...more,
  });

const NONE = { apps: [], had: [] };

const live = { id: "1", state: "working", app: ARENA.file } as RunView;

describe("an application's address", () => {
  it("shows the application", () => {
    expect(page({ at: AT_ARENA })).toMatchObject({ app: ARENA, inApp: true, missing: null, making: false });
  });

  it("shows the run making it until it is listed", () => {
    expect(page({ at: AT_ARENA, ...NONE, runs: [live] })).toMatchObject({ app: null, run: live, missing: null });
  });

  it("shows the run that made it and took it back, but is missing once it was removed later", () => {
    const ended = { ...live, state: "failed", new_app: "", files: [], undoable: false } as RunView;
    expect(page({ at: AT_ARENA, ...NONE, runs: [ended] })).toMatchObject({ run: ended, missing: null });
    const kept = { ...ended, state: "done", files: [{ path: ARENA.file, change: "added" }] } as RunView;
    expect(page({ at: AT_ARENA, ...NONE, runs: [kept] })).toMatchObject({ run: null, missing: "app" });
  });

  it("has a run of its own only when that is about it and known to be this folder's", () => {
    expect(page({ at: AT_ARENA, runs: [live] }).own).toBe(live);
    expect(page({ at: AT_ARENA, runs: [live], runsKnown: false })).toMatchObject({ run: live, own: null });
    const other = { ...live, app: "maze.jsonl" } as RunView;
    expect(page({ at: AT_ARENA, runs: [other] })).toMatchObject({ run: other, own: null });
    expect(page({ runs: [live] }).own).toBeNull();
  });

  it("is missing only once the applications and the runs are known", () => {
    expect(page({ at: AT_ARENA, ...NONE }).missing).toBe("app");
    expect(page({ at: AT_ARENA, ...NONE, known: false }).missing).toBeNull();
    expect(page({ at: AT_ARENA, ...NONE, runsKnown: false }).missing).toBeNull();
  });

  it("is taken for its page until the folders and applications are read", () => {
    expect(page({ at: AT_ARENA, folder: null, folders: false, ...NONE, known: false }).inApp).toBe(true);
    expect(page({ at: AT_ARENA, ...NONE, known: false }).inApp).toBe(true);
    expect(page({ at: AT_ARENA, ...NONE }).inApp).toBe(false);
  });

  it("of another folder is missing, but gives way to home under the settings", () => {
    const at = appPath("b2", ARENA.file);
    expect(page({ at })).toMatchObject({ route: null, missing: "app" });
    expect(page({ at, covering: true })).toMatchObject({ route: null, missing: null });
  });
});

describe("a prompt for a new application", () => {
  const asked = { id: "1", state: "asking", new: true } as RunView;
  const at = newPath("a1");

  it("is on the page it was asked for on until its plan names the application", () => {
    expect(page({ at, runs: [asked] })).toMatchObject({ making: true, run: asked, own: asked });
    expect(page({ at, runs: [asked], runsKnown: false })).toMatchObject({ run: asked, own: null });
    expect(page({ at, runs: [{ ...asked, app: "pong.jsonl" }] })).toMatchObject({ run: null, own: null });
    expect(page({ at, runs: [live] }).run).toBeNull();
  });

  it("stays there once it ended with none, however it did, until it is closed or another is sent", () => {
    for (const state of ["done", "failed", "stopped"] as const) {
      const ended = { ...asked, state };
      expect(page({ at, runs: [ended] }).run).toBe(ended);
      expect(page({ at, runs: [{ ...ended, dismissed: true }] }).run).toBeNull();
      expect(page({ at, runs: [{ ...live, id: "2" }, ended] }).run).toBeNull();
    }
  });

  it("is on the home page too while it goes on, and on an empty folder's in either form", () => {
    expect(page({ runs: [asked] })).toMatchObject({ making: false, latest: asked });
    expect(page({ ...NONE, runs: [asked] })).toMatchObject({ making: false, latest: asked });
    for (const state of ["done", "failed", "stopped"] as const) {
      const ended = { ...asked, state };
      expect(page({ ...NONE, runs: [ended] })).toMatchObject({ making: true, run: ended });
    }
  });
});

describe("a folder's address", () => {
  it("is missing when the folder is not listed, but gives way to home under the settings", () => {
    for (const at of [homePath("b2"), newPath("b2")]) {
      expect(page({ at })).toMatchObject({ missing: "project", making: false });
      expect(page({ at, covering: true })).toMatchObject({ missing: null, making: false });
    }
    expect(page({ at: homePath("a1") }).missing).toBeNull();
  });
});

describe("the page a new application is asked for on", () => {
  it("has an address of its own", () => {
    expect(page({ at: NEW }).making).toBe(true);
    expect(page({ at: newPath("a1") }).making).toBe(true);
    expect(page().making).toBe(false);
  });

  it("stands for the home page of an empty folder", () => {
    expect(page(NONE).making).toBe(true);
    expect(page({ ...NONE, known: false }).making).toBe(false);
    expect(page({ ...NONE, homeless: true }).making).toBe(false);
    expect(page({ apps: [], had: ["archived.jsonl"] }).making).toBe(false);
  });

  it("gives way to a run the home page shows", () => {
    expect(page({ ...NONE, runs: [live] })).toMatchObject({ latest: live, making: false });
  });
});

describe("the home page's run", () => {
  it("waits for the applications and the runs to be asked for", () => {
    expect(page({ ...NONE, runs: [live], tried: false }).latest).toBeNull();
    expect(page({ ...NONE, runs: [live], runsTried: false }).latest).toBeNull();
  });
});
