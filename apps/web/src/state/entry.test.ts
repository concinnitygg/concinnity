import { describe, expect, it } from "vitest";
import { entryOf, pageAt, placeAfter } from "./entry";
import { HOME, homePath, settingsPath } from "./routes";

const at = (path: string, under: string | null = null) => ({ path, entry: { id: "a", under } });

describe("placeAfter", () => {
  it("gives a page an entry of its own", () => {
    expect(placeAfter(at("/"), homePath("3f9a"), "b")).toEqual({
      path: homePath("3f9a"),
      entry: { id: "b", under: null },
      replaces: false,
    });
  });

  it("opens the settings over the page, and keeps their one entry from tab to tab", () => {
    const home = homePath("3f9a");
    const opened = placeAfter(at(home), settingsPath("agent"), "b");
    expect(opened).toMatchObject({ entry: { id: "b", under: home }, replaces: false });
    expect(placeAfter(opened, settingsPath("storage"), "c")).toEqual({
      path: settingsPath("storage"),
      entry: { id: "b", under: home },
      replaces: true,
    });
  });
});

describe("pageAt", () => {
  it("is the page the settings were opened over, or home when they were opened by their address", () => {
    expect(pageAt(at(homePath("3f9a")))).toBe(homePath("3f9a"));
    expect(pageAt(at(settingsPath("agent"), homePath("3f9a")))).toBe(homePath("3f9a"));
    expect(pageAt(at(settingsPath("agent")))).toBe(HOME);
  });
});

describe("entryOf", () => {
  it("reads back an entry, and nothing the page did not write", () => {
    expect(entryOf({ id: "a", under: "/" })).toEqual({ id: "a", under: "/" });
    expect(entryOf({ id: "a" })).toEqual({ id: "a", under: null });
    for (const state of [null, undefined, "a", {}, { id: 1 }]) expect(entryOf(state)).toBeNull();
  });
});
