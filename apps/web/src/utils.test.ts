import { describe, expect, it } from "vitest";
import { baseName, fmtBytes, fmtUptime, placeMenu, why } from "./utils";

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

describe("placeMenu", () => {
  const button = (top: number, right: number) => ({ top, bottom: top + 30, right });

  it("opens under its button, its right edge on the button's", () => {
    expect(placeMenu(button(100, 500), 200, 1000, 800)).toEqual({
      left: 300,
      side: { top: 136, maxHeight: 656 },
    });
  });

  it("opens over its button when there is more room there", () => {
    expect(placeMenu(button(700, 500), 200, 1000, 800)).toEqual({
      left: 300,
      side: { bottom: 106, maxHeight: 686 },
    });
  });

  it("stays inside the page's sides", () => {
    expect(placeMenu(button(100, 1100), 200, 1000, 800).left).toBe(792);
    expect(placeMenu(button(100, 50), 200, 1000, 800).left).toBe(8);
  });

  it("gets no taller than asked, and leaves the margin asked for", () => {
    const room = { margin: 6, tallest: 560 };
    expect(placeMenu(button(700, 500), 200, 1000, 800, room).side).toEqual({ bottom: 106, maxHeight: 560 });
    expect(placeMenu(button(300, 500), 200, 1000, 800, room).side).toEqual({ top: 336, maxHeight: 458 });
  });
});
