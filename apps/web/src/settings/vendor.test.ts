import { describe, expect, it } from "vitest";
import { actionOf, fetchedNote, installedText, type Component } from "./vendor";

const dxc = (installed: Component["installed"]): Component => ({
  name: "dxc",
  summary: "The shader compiler",
  release: "1.9.2607",
  installed,
  licenses: [],
  accept: false,
});

describe("actionOf", () => {
  it("offers the pinned release until it is installed, whatever else is", () => {
    expect(actionOf(dxc({ state: "missing" }))).toBe("Download");
    expect(actionOf(dxc({ state: "other", release: "1.8.0" }))).toBe("Install 1.9.2607");
    expect(actionOf(dxc({ state: "other", release: "1.10.0" }))).toBe("Install 1.9.2607");
    expect(actionOf(dxc({ state: "installed" }))).toBeNull();
    expect(actionOf(dxc({ state: "unstaged" }))).toBe("Stage");
  });
});

describe("installedText", () => {
  it("names the release installed when it is not the pinned one", () => {
    expect(installedText(dxc({ state: "missing" }))).toBe("Not installed");
    expect(installedText(dxc({ state: "other", release: "1.8.0" }))).toBe("1.8.0 installed");
    expect(installedText(dxc({ state: "installed" }))).toBe("Installed");
    expect(installedText(dxc({ state: "unstaged" }))).toBe("Installed, not staged");
  });
});

describe("fetchedNote", () => {
  it("says when an SDK applies, or why it was not staged", () => {
    expect(fetchedNote("dxc", {})).toBeNull();
    expect(fetchedNote("xess", { next_start: true })).toEqual({
      text: "xess applies the next time the server starts.",
      error: false,
    });
    expect(fetchedNote("xess", { stage_error: "in use" })).toEqual({
      text: "xess was installed, but its libraries could not be staged: in use",
      error: true,
    });
  });
});
