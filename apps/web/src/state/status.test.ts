import { describe, expect, it } from "vitest";
import type { LogEntry, StatusLine } from "./feed";
import { latestRun, progressWidth, runErrors } from "./status";

const line = (seq: number, run: number, at: number, extra: Partial<StatusLine> = {}): StatusLine => ({
  seq,
  run,
  line: `line ${seq}`,
  progress: null,
  state: "running",
  at,
  ...extra,
});

const log = (at: number, level: string): LogEntry => ({ seq: at, level, target: "t", message: `at ${at}`, at });

describe("latestRun", () => {
  it("holds the lines of the run the last line belongs to", () => {
    const lines = [line(1, 1, 10), line(2, 2, 20), line(3, 1, 30), line(4, 2, 40)];
    expect(latestRun(lines).map((l) => l.seq)).toEqual([2, 4]);
    expect(latestRun([])).toEqual([]);
  });
});

describe("runErrors", () => {
  it("holds the errors logged since the run began", () => {
    const run = [line(1, 1, 20), line(2, 1, 40)];
    const logs = [log(10, "ERROR"), log(20, "ERROR"), log(30, "WARN"), log(50, "ERROR")];
    expect(runErrors(logs, run).map((l) => l.at)).toEqual([20, 50]);
    expect(runErrors(logs, [])).toEqual([]);
  });
});

describe("progressWidth", () => {
  it("shows a running line's fraction and nothing for the rest", () => {
    expect(progressWidth(line(1, 1, 0, { progress: 0.256 }))).toBe("26%");
    expect(progressWidth(line(1, 1, 0, { progress: 1.4 }))).toBe("100%");
    expect(progressWidth(line(1, 1, 0))).toBeNull();
    expect(progressWidth(line(1, 1, 0, { progress: 1, state: "done" }))).toBeNull();
  });
});
