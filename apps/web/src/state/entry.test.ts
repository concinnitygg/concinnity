import { describe, expect, it } from "vitest";
import { entryOf, folderAt, pageAt, placeAfter } from "./entry";
import { HOME, homePath, settingsPath } from "./routes";

const at = (path: string, under: string | null = null, opened: string | null = null) => ({
  path,
  entry: { id: "a", under, opened },
});

describe("placeAfter", () => {
  it("gives a page an entry of its own", () => {
    expect(placeAfter(at("/"), homePath("3f9a"), "b")).toEqual({
      path: homePath("3f9a"),
      entry: { id: "b", under: null, opened: null },
      replaces: false,
    });
  });

  it("opens the settings over the page, and keeps their one entry from tab to tab", () => {
    const home = homePath("3f9a");
    const opened = placeAfter(at(home), settingsPath("agent"), "b");
    expect(opened).toMatchObject({ entry: { id: "b", under: home }, replaces: false });
    expect(placeAfter(opened, settingsPath("storage"), "c")).toEqual({
      path: settingsPath("storage"),
      entry: { id: "b", under: home, opened: null },
      replaces: true,
    });
  });

  it("keeps the folder opened from the settings from tab to tab, and drops it on leaving them", () => {
    const over = at(settingsPath("folders"), homePath("3f9a"), "77c1");
    expect(placeAfter(over, settingsPath("agent"), "b").entry).toEqual(over.entry);
    expect(placeAfter(over, homePath("3f9a"), "b").entry.opened).toBeNull();
  });
});

describe("pageAt", () => {
  it("is the page the settings were opened over, or home when they were opened by their address", () => {
    expect(pageAt(at(homePath("3f9a")))).toBe(homePath("3f9a"));
    expect(pageAt(at(settingsPath("agent"), homePath("3f9a")))).toBe(homePath("3f9a"));
    expect(pageAt(at(settingsPath("agent")))).toBe(HOME);
  });
});

describe("folderAt", () => {
  it("is the folder the address names, or that of the page under the settings", () => {
    expect(folderAt(at(homePath("3f9a")))).toBe("3f9a");
    expect(folderAt(at(settingsPath("folders"), homePath("3f9a")))).toBe("3f9a");
    expect(folderAt(at(settingsPath("folders")))).toBeNull();
  });

  it("is the folder opened from the settings, also as read back after a reload", () => {
    const { path, entry } = at(settingsPath("folders"), homePath("3f9a"), "77c1");
    expect(folderAt({ path, entry: entryOf(structuredClone(entry))! })).toBe("77c1");
  });
});

describe("entryOf", () => {
  it("reads back an entry, and nothing the page did not write", () => {
    expect(entryOf({ id: "a", under: "/", opened: "3f9a" })).toEqual({ id: "a", under: "/", opened: "3f9a" });
    expect(entryOf({ id: "a" })).toEqual({ id: "a", under: null, opened: null });
    for (const state of [null, undefined, "a", {}, { id: 1 }]) expect(entryOf(state)).toBeNull();
  });
});
