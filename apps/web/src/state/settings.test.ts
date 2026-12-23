import { describe, expect, it } from "vitest";
import { ALL_PROJECTS, cappedNote, heldNote, numberLeft, sectionsOf, standingOf, wholeNumber, type Field } from "./settings";

function field(name: string, over: Partial<Field> = {}): Field {
  return {
    name,
    label: name,
    description: "",
    kind: { type: "flag" },
    unset: "",
    live: true,
    tab: "apps",
    scope: "project",
    role: "own",
    ...over,
  };
}

describe("sectionsOf", () => {
  it("splits a tab with limits into defaults and limits", () => {
    const fields = [field("hud", { role: "default" }), field("limit_fps", { role: "limit" }), field("mcp", { tab: "general" })];
    const sections = sectionsOf(fields, "apps");
    expect(sections.map((s) => [s.heading, s.fields.map((f) => f.name)])).toEqual([
      ["Defaults", ["hud"]],
      ["Limits", ["limit_fps"]],
    ]);
  });

  it("leaves any other tab whole", () => {
    expect(sectionsOf([field("mcp", { tab: "general" })], "general")).toEqual([
      { heading: null, note: null, fields: [field("mcp", { tab: "general" })] },
    ]);
  });
});

describe("standingOf", () => {
  it("says what a project may set and what it has", () => {
    const port = field("port", { scope: "user" });
    const hud = field("hud");
    expect(standingOf(port, ALL_PROJECTS, [])).toBe("editable");
    expect(standingOf(port, "/arena", [])).toBe("user-only");
    expect(standingOf(hud, "/arena", [])).toBe("editable");
    expect(standingOf(hud, "/arena", ["hud"])).toBe("overridden");
  });
});

describe("wholeNumber", () => {
  it("keeps the nearest number the field takes", () => {
    const typed = ["3", "50", "51", "0", "-4", "2.6"];
    expect(typed.map((text) => wholeNumber(text, 50))).toEqual([3, 50, 50, 1, 1, 3]);
  });

  it("keeps nothing of what is no number", () => {
    expect(["", " ", "ten"].map((text) => wholeNumber(text, 50))).toEqual([null, null, null]);
  });
});

describe("numberLeft", () => {
  const limit = { bad: false, had: 60, most: 100, clears: true };

  it("clears a limit only when it was emptied, not when what was typed is no number", () => {
    expect(numberLeft("", limit)).toBeNull();
    expect(numberLeft("", { ...limit, bad: true })).toBe(60);
    expect(numberLeft("", { ...limit, bad: true, had: null })).toBeNull();
  });

  it("keeps what was typed, and what a field that never clears had", () => {
    expect(numberLeft("30", limit)).toBe(30);
    expect(numberLeft("", { ...limit, clears: false })).toBe(60);
  });
});

describe("heldNote", () => {
  it("says what a limit the project would raise stays at", () => {
    const values = { limit_fps: 120, job_threads: 2 };
    const described = { path: null, shown: null, tabs: [], fields: [], values, overridden: [], held: { limit_fps: 240 }, ignored: null };
    expect(heldNote(described, "limit_fps")).toContain("so 120 is used");
    expect(heldNote(described, "job_threads")).toBeNull();
  });
});

describe("cappedNote", () => {
  it("names what holds a session back, if anything does", () => {
    expect(cappedNote(undefined)).toBeNull();
    expect(cappedNote([])).toBeNull();
    expect(cappedNote(["limit_fps", "max_memory_mb"])).toBe("Held back: frame rate, memory");
  });
});
