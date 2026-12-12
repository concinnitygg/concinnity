import { describe, expect, it } from "vitest";
import { atLeast } from "./levels";

describe("atLeast", () => {
  it("admits the floor and what is more severe", () => {
    expect(atLeast("ERROR", "WARN")).toBe(true);
    expect(atLeast("WARN", "WARN")).toBe(true);
    expect(atLeast("INFO", "WARN")).toBe(false);
    expect(atLeast("DEBUG", "INFO")).toBe(true);
    expect(atLeast("DEBUG", "WARN")).toBe(false);
  });
});
