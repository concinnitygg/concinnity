import { describe, expect, it } from "vitest";
import { roundTo } from "./focus";

describe("roundTo", () => {
  it("wraps Tab at both ends and leaves the rest to the browser", () => {
    expect([0, 1, 2].map((at) => roundTo(at, 3, false))).toEqual([null, null, 0]);
    expect([0, 1, 2].map((at) => roundTo(at, 3, true))).toEqual([2, null, null]);
    expect(roundTo(0, 1, false)).toBe(0);
    expect(roundTo(-1, 0, true)).toBeNull();
  });
});
