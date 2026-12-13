import { describe, expect, it } from "vitest";
import { baseName, fmtBytes, fmtUptime, why } from "./utils";

describe("fmtBytes", () => {
  it("reads in the unit that fits", () => {
    expect(fmtBytes(512)).toBe("512 B");
    expect(fmtBytes(512 * 1024 ** 2)).toBe("512 MB");
    expect(fmtBytes(1.5 * 1024 ** 3)).toBe("1.5 GB");
    expect(fmtBytes(48 * 1024 ** 3)).toBe("48 GB");
    expect(fmtBytes(25.04 * 1024 ** 3)).toBe("25 GB");
    expect(fmtBytes(4096 * 1024 ** 4)).toBe("4096 TB");
  });
});

describe("fmtUptime", () => {
  it("reads in its two largest units", () => {
    expect(fmtUptime(-5)).toBe("0s");
    expect(fmtUptime(42_000)).toBe("42s");
    expect(fmtUptime(725_000)).toBe("12m 05s");
    expect(fmtUptime(3 * 3_600_000 + 7 * 60_000)).toBe("3h 07m");
    expect(fmtUptime(52 * 3_600_000)).toBe("2d 4h");
  });
});

describe("baseName", () => {
  it("is the folder's own name", () => {
    expect(baseName("/work/arena")).toBe("arena");
    expect(baseName("C:\\work\\arena\\")).toBe("arena");
    expect(baseName("/")).toBe("/");
  });
});

describe("why", () => {
  it("is an error's message or the thing itself", () => {
    expect(why(new Error("gone"))).toBe("gone");
    expect(why("refused")).toBe("refused");
  });
});
