import { describe, expect, it } from "vitest";
import { deletableLine, deletableNotes, putBackNote, type Deletable } from "./deletable";

const found = (change: Partial<Deletable>): Deletable => ({
  files: 0,
  edited: 0,
  folders: [],
  shared: [],
  seen: "",
  blocked: null,
  saves: true,
  ...change,
});

describe("deletableLine", () => {
  it("says how many files go, or why none does", () => {
    expect(deletableLine(found({ files: 1 }))).toBe("1 file agents made for it. Files you added stay.");
    expect(deletableLine(found({}))).toContain("No files are listed");
    expect(deletableLine(found({ shared: [{ by: "Market", files: 2 }] }))).toContain("used elsewhere");
    expect(deletableLine({ blocked: "assets/a.jsonl cannot be read" })).toContain("assets/a.jsonl");
  });
});

describe("deletableNotes", () => {
  it("counts the files changed by hand and those others use", () => {
    expect(deletableNotes(found({ files: 3 }))).toEqual([]);
    const shared = [
      { by: "Market", files: 6 },
      { by: "Arena", files: 1 },
    ];
    expect(deletableNotes(found({ files: 3, edited: 2, shared }))).toEqual([
      "2 of these were changed by hand since.",
      "6 more stay because Market uses them.",
      "1 more stays because Arena uses it.",
    ]);
  });
});

describe("putBackNote", () => {
  it("names the files in the way, and says nothing once all are back", () => {
    expect(putBackNote({ in_the_way: [], failed: null })).toBeNull();
    expect(putBackNote({ in_the_way: ["assets/a.jsonl"], failed: null })).toContain("assets/a.jsonl");
    expect(putBackNote({ in_the_way: [], failed: "the disk is full" })).toContain("the disk is full");
  });
});
