import { describe, expect, it } from "vitest";
import { appPath, appRoute, within } from "./routes";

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

describe("within", () => {
  it("holds for a root and what is under it, not for what starts like it", () => {
    expect(within("/settings", "/settings")).toBe(true);
    expect(within("/settings/agent", "/settings")).toBe(true);
    expect(within("/settings-old", "/settings")).toBe(false);
  });
});
