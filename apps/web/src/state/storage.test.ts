import { describe, expect, it } from "vitest";
import {
  clearKey,
  clearNote,
  diskLine,
  goesWhole,
  keptIn,
  partsOf,
  projectName,
  share,
  stateNote,
  undoLine,
  wholeOf,
  type ProjectUse,
  type Usage,
} from "./storage";

const MB = 1024 ** 2;

const arena: ProjectUse = {
  folder: "/work/arena",
  state: "there",
  bytes: 131 * MB,
  outputs: "arena-0123456789ab",
  kept: "aaaaaaaaaaaaaaaa",
  build: 100 * MB,
  saves: [
    { app: "arena.jsonl", bytes: 5 * MB },
    { app: "levels/two.jsonl", bytes: MB },
  ],
  undo: 20 * MB,
  prompts: 12,
  undoable: 3,
};

const usage: Usage = {
  folder: "/home/me/.concinnity",
  disk: { total: 1000 * 1024 ** 3, free: 300 * 1024 ** 3 },
  bytes: 200 * MB,
  projects: [arena],
  versions: [{ name: "1.2.3", bytes: 40 * MB, running: true }],
  downloads: 0,
  other: 29 * MB,
};

describe("storage", () => {
  it("splits the folder by kind, with what no row counts as the rest", () => {
    expect(partsOf(usage).map(({ id, bytes }) => [id, bytes / MB])).toEqual([
      ["build", 100],
      ["saves", 6],
      ["undo", 20],
      ["versions", 40],
      ["other", 34],
    ]);
  });

  it("draws a small part as a sliver and nothing as nothing", () => {
    expect(share(50, 100)).toBe(50);
    expect(share(1, 1_000_000)).toBe(0.5);
    expect(share(0, 100)).toBe(0);
    expect(share(5, 0)).toBe(0);
    expect(share(200, 100)).toBe(100);
  });

  it("says what is used and what is free", () => {
    expect(diskLine(usage)).toBe("Concinnity uses 200 MB. 300 GB of 1000 GB is free.");
    expect(diskLine({ ...usage, disk: null })).toBe("Concinnity uses 200 MB.");
  });

  it("names a project by its folder", () => {
    expect(projectName(arena)).toBe("arena");
    expect(projectName({ ...arena, folder: "C:\\work\\Garden\\" })).toBe("Garden");
    expect(projectName({ ...arena, folder: null })).toBe("Unknown project");
  });

  it("counts the prompts and those that can be undone", () => {
    expect(undoLine(arena)).toBe("12 past prompts, 3 can still be undone");
    expect(undoLine({ ...arena, prompts: 1, undoable: 0 })).toBe("1 past prompt, none can be undone");
    expect(undoLine({ ...arena, prompts: 0, undoable: 0 })).toBe("no past prompts");
  });

  it("says what goes before it does", () => {
    expect(clearNote({ what: "undo", kept: "k" }, arena)).toContain("stay listed");
    const whole = clearNote(wholeOf(arena), arena);
    expect(whole).toContain("If /work/arena is on a drive that isn't connected, connect it instead.");
    expect(whole).toContain("saves, app settings and past prompts for good");
    expect(clearNote({ what: "saves", outputs: "x", app: "arena.jsonl" }, arena)).toContain("can't be brought back");
  });

  it("offers all of a project only when its folder is not found", () => {
    expect(goesWhole(arena)).toBe(false);
    expect(goesWhole({ ...arena, state: "unchecked" })).toBe(false);
    expect(goesWhole({ ...arena, state: "missing" })).toBe(true);
    expect(goesWhole({ ...arena, state: "unknown" })).toBe(false);
    expect(keptIn({ ...arena, kept: null }, "/home/me/.concinnity")).toContain(
      "It is in projects/arena-0123456789ab under /home/me/.concinnity.",
    );
    expect(stateNote(arena)).toBeNull();
    expect(stateNote({ ...arena, state: "unchecked" })).toBe("Folder can't be read");
  });

  it("asks for all of a project by the names the server gave", () => {
    expect(wholeOf(arena)).toEqual({ what: "project", outputs: "arena-0123456789ab", kept: "aaaaaaaaaaaaaaaa" });
    expect(wholeOf({ ...arena, outputs: null })).toEqual({ what: "project", kept: "aaaaaaaaaaaaaaaa" });
    expect(clearKey({ what: "saves", outputs: "o", app: "a" })).not.toBe(clearKey({ what: "saves", outputs: "o", app: "b" }));
  });
});
