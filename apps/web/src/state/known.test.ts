import { describe, expect, it } from "vitest";
import { readKnown, REREADS } from "./known";

// Numbers reads from 1.
function numbering() {
  let n = 0;
  return () => ++n;
}

// A feed whose number moves on by the steps given, one for each time it is read.
function counter(steps: number[]) {
  let at = 0;
  let calls = 0;
  return async () => (at += steps[calls++] ?? 0);
}

describe("readKnown", () => {
  it("marks a quiet read with the number before it", async () => {
    let reads = 0;
    const read = async () => ({ settings: { n: ++reads } });
    expect(await readKnown(read, counter([4, 0]), numbering(), true)).toEqual({
      rev: 4,
      read: 1,
      patch: { settings: { n: 1 } },
    });
  });

  it("reads again while an event comes during the read", async () => {
    let reads = 0;
    const read = async () => ({ settings: { n: ++reads } });
    const known = await readKnown(read, counter([4, 1, 0, 0]), numbering(), true);
    expect(known).toEqual({ rev: 5, read: 2, patch: { settings: { n: 2 } } });
  });

  it("gives up rereading after a few tries", async () => {
    let reads = 0;
    const read = async () => ({ settings: { n: ++reads } });
    await readKnown(read, counter(Array(20).fill(1)), numbering(), true);
    expect(reads).toBe(REREADS + 1);
  });

  it("makes a read that changes something once", async () => {
    let reads = 0;
    const read = async () => ({ settings: { n: ++reads } });
    expect(await readKnown(read, counter([4, 1]), numbering(), false)).toEqual({
      rev: 4,
      read: 1,
      patch: { settings: { n: 1 } },
    });
  });
});
