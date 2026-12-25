import { describe, expect, it } from "vitest";
import {
  HOME,
  NEW,
  appPath,
  appRoute,
  folderOf,
  folderRoute,
  homePath,
  newPath,
  settingsPath,
  settingsTab,
  settled,
  within,
} from "./routes";

describe("appRoute", () => {
  it("reads back what appPath wrote, whatever the file is called", () => {
    for (const file of ["arena.jsonl", "apps/garden.jsonl", "a b%.jsonl", "caf\u00e9.jsonl"]) {
      const path = appPath("3f9a", file);
      expect(path.split("/")).toHaveLength(4);
      expect(appRoute(path)).toEqual({ folder: "3f9a", file });
    }
  });

  it("is null for any other address", () => {
    for (const path of ["/", "/settings/agent", "/app", "/app/3f9a", "/app/3f9a/", "/app/3f9a/a/b", "/app/%E0/a", "/apps/3f9a/a"]) {
      expect(appRoute(path), path).toBeNull();
    }
  });
});

describe("folderRoute", () => {
  it("reads back what homePath and newPath wrote", () => {
    for (const folder of ["3f9a", "a b/%", null]) {
      expect(folderRoute(homePath(folder))).toEqual({ folder, asksNew: false });
      expect(folderRoute(newPath(folder))).toEqual({ folder, asksNew: true });
    }
  });

  it("is null for any other address", () => {
    for (const path of ["/project", "/project/", "/project/new", "/project/3f9a/a", "/project/%E0", "/a/3f9a", "/settings"]) {
      expect(folderRoute(path), path).toBeNull();
    }
  });
});

describe("settled", () => {
  it("names the open folder where the address names none", () => {
    expect(settled(HOME, "3f9a")).toBe(homePath("3f9a"));
    expect(settled(NEW, "3f9a")).toBe(newPath("3f9a"));
    expect(settled(NEW, null)).toBe(NEW);
  });

  it("leads home from an address that is no page's", () => {
    expect(settled("/nonsense", "3f9a")).toBe(homePath("3f9a"));
    expect(settled("/app/%E0/a", null)).toBe(HOME);
  });

  it("leaves a page's own address alone, another folder's too", () => {
    for (const path of [homePath("b2"), newPath("b2"), appPath("b2", "a.jsonl"), settingsPath("agent")]) {
      expect(settled(path, "3f9a")).toBe(path);
    }
  });
});

describe("folderOf", () => {
  it("is the folder a page is in", () => {
    expect(folderOf(appPath("3f9a", "a.jsonl"))).toBe("3f9a");
    expect(folderOf(newPath("3f9a"))).toBe("3f9a");
    expect(folderOf(HOME)).toBeNull();
  });
});

describe("settingsTab", () => {
  it("is the tab the address names, if it does", () => {
    expect(settingsTab(settingsPath("agent"))).toBe("agent");
    for (const path of ["/settings", "/settings/", "/settings/%E0", "/"]) expect(settingsTab(path), path).toBeNull();
  });
});

describe("within", () => {
  it("holds for a root and what is under it, not for what starts like it", () => {
    expect(within("/settings", "/settings")).toBe(true);
    expect(within("/settings/agent", "/settings")).toBe(true);
    expect(within("/settings-old", "/settings")).toBe(false);
  });
});
