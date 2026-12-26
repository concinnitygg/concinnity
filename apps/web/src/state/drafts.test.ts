import { describe, expect, it } from "vitest";
import { draftKey, withDraft, withoutGone, type Drafts } from "./drafts";

describe("drafts", () => {
  it("keeps a draft by its folder and what it is about", () => {
    const pong = draftKey("/a", "pong.jsonl");
    let drafts: Drafts = {};
    drafts = withDraft(drafts, pong, { text: "faster" });
    drafts = withDraft(drafts, draftKey("/a"), { text: "", starter: "Racing" });
    expect(drafts[pong]).toEqual({ text: "faster" });
    expect(drafts[draftKey("/a")]?.starter).toBe("Racing");
    expect(drafts[draftKey("/b", "pong.jsonl")]).toBeUndefined();
  });

  it("takes away a draft that is sent or emptied", () => {
    const key = draftKey("/a");
    const one = withDraft({}, key, { text: "a maze" });
    expect(withDraft(one, key, null)).toEqual({});
    expect(withDraft(one, key, { text: "" })).toEqual({});
    expect(withDraft(one, "other", null)).toBe(one);
  });

  it("drops the drafts about applications the folder no longer has", () => {
    let drafts: Drafts = {};
    drafts = withDraft(drafts, draftKey("/a", "pong.jsonl"), { text: "faster" });
    drafts = withDraft(drafts, draftKey("/a", "gone.jsonl"), { text: "bigger" });
    drafts = withDraft(drafts, draftKey("/b", "gone.jsonl"), { text: "louder" });
    drafts = withDraft(drafts, draftKey("/a"), { text: "a maze" });
    const left = withoutGone(drafts, "/a", ["pong.jsonl"]);
    expect(Object.keys(left).sort()).toEqual(
      [draftKey("/a", "pong.jsonl"), draftKey("/b", "gone.jsonl"), draftKey("/a")].sort(),
    );
    expect(withoutGone(left, "/a", ["pong.jsonl"])).toBe(left);
  });
});
