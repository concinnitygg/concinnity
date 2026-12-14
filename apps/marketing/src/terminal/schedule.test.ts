import { expect, test } from "vitest";

import { schedule, type Pace } from "./schedule";

const PACE: Pace = { beforeCommandMs: 100, typeMs: 10, afterCommandMs: 50, outputMs: 20 };

test("a command shows its prompt, then one more character per cue", () => {
  expect(schedule([{ kind: "command", text: "cn" }], PACE)).toEqual([
    { atMs: 100, step: 0, chars: 0 },
    { atMs: 110, step: 0, chars: 1 },
    { atMs: 120, step: 0, chars: 2 },
  ]);
});

test("output follows the command after its wait and its own pause", () => {
  const cues = schedule(
    [{ kind: "command", text: "cn" }, { kind: "output" }, { kind: "output", pauseMs: 500 }],
    PACE,
  );
  expect(cues.slice(3)).toEqual([
    { atMs: 190, step: 1, chars: 0 },
    { atMs: 690, step: 2, chars: 0 },
  ]);
});

test("a second command waits for the output before it", () => {
  const cues = schedule(
    [{ kind: "command", text: "a" }, { kind: "output" }, { kind: "command", text: "b" }],
    PACE,
  );
  expect(cues.filter((cue) => cue.step === 2)).toEqual([
    { atMs: 280, step: 2, chars: 0 },
    { atMs: 290, step: 2, chars: 1 },
  ]);
});

test("cues never run backward", () => {
  const cues = schedule(
    [
      { kind: "command", text: "cn add scene.glb" },
      { kind: "output", pauseMs: 0 },
      { kind: "command", text: "" },
      { kind: "output" },
    ],
    PACE,
  );
  const times = cues.map((cue) => cue.atMs);
  expect(times).toEqual([...times].sort((a, b) => a - b));
});

test("no steps means no cues", () => {
  expect(schedule([], PACE)).toEqual([]);
});
