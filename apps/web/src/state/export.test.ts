import { describe, expect, it } from "vitest";
import type { RunView } from "./agent";
import {
  exportBlocked,
  exportLine,
  exportOf,
  exportWait,
  shortPath,
  showLabel,
  targetName,
  WAIT_FOR_EXPORT,
  type ExportView,
} from "./export";
import type { StatusLine } from "./status";

const RUNNING: ExportView = {
  run: 3,
  folder: "/work",
  file: "assets/arena.jsonl",
  name: "Arena",
  state: "running",
  path: null,
  error: null,
};
const DONE: ExportView = { ...RUNNING, state: "done", path: "/work/dist/Arena-0.1.0-mac" };

describe("an export", () => {
  it("holds its own project while it runs, and every other export", () => {
    expect(exportWait(RUNNING, "/work")).toBe(WAIT_FOR_EXPORT);
    expect(exportWait(RUNNING, "/other")).toBeNull();
    expect(exportWait(DONE, "/work")).toBeNull();
    expect(exportWait(null, "/work")).toBeNull();
    expect(exportBlocked(RUNNING, {}, "/other")).toMatch(/Arena is being exported/);
    expect(exportBlocked(DONE, {}, "/work")).toBeNull();
  });

  it("waits for a prompt in its project alone", () => {
    const run = (state: string) => ({ 7: { folder: "/work", state } as RunView });
    expect(exportBlocked(null, run("working"), "/work")).toMatch(/prompt/);
    expect(exportBlocked(null, run("working"), "/other")).toBeNull();
    expect(exportBlocked(null, run("done"), "/work")).toBeNull();
  });

  it("is of one app, by its folder and file", () => {
    expect(exportOf(DONE, "/work", "assets/arena.jsonl")).toBe(DONE);
    expect(exportOf(DONE, "/work", "assets/garden.jsonl")).toBeNull();
    expect(exportOf(DONE, "/other", "assets/arena.jsonl")).toBeNull();
  });

  it("shows the latest of its own status lines", () => {
    const line = (seq: number, run: number): StatusLine => ({
      seq,
      run,
      line: `line ${seq}`,
      progress: null,
      state: "running",
      at: seq,
    });
    expect(exportLine(RUNNING, [line(1, 3), line(2, 3), line(3, 4)])?.seq).toBe(2);
    expect(exportLine(RUNNING, [line(3, 4)])).toBeNull();
  });
});

describe("the system", () => {
  it("is named, and shows a folder, in its own words", () => {
    expect(targetName("macos")).toBe("macOS (this computer)");
    expect(["macos", "windows", "linux"].map(showLabel)).toEqual([
      "Show in Finder",
      "Show in File Explorer",
      "Open folder",
    ]);
  });
});

describe("shortPath", () => {
  it("starts a path in the project at the project's folder", () => {
    expect(shortPath("/home/me/my-project", "/home/me/my-project/dist")).toBe("my-project/dist");
    expect(shortPath("C:\\Users\\me\\my-project", "C:\\Users\\me\\my-project\\dist\\arena")).toBe(
      "my-project/dist/arena",
    );
  });

  it("keeps a path outside the project whole", () => {
    expect(shortPath("/home/me/my-project", "/mnt/exports")).toBe("/mnt/exports");
    expect(shortPath("/home/me/my-project", "/home/me/my-project-2/dist")).toBe("/home/me/my-project-2/dist");
  });
});
