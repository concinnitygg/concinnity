import { describe, expect, it } from "vitest";
import { fmtDuration, why } from "./utils";

describe("fmtDuration", () => {
  it("reads in milliseconds, then seconds", () => {
    expect(fmtDuration(12)).toBe("12 ms");
    expect(fmtDuration(1500)).toBe("1.50 s");
    expect(fmtDuration(42000)).toBe("42.0 s");
  });
});

describe("why", () => {
  it("is an error's message or the thing itself", () => {
    expect(why(new Error("gone"))).toBe("gone");
    expect(why("refused")).toBe("refused");
  });
});
