import { describe, expect, it } from "vitest";
import {
  accept,
  answered,
  canResend,
  MAX_FILE,
  next,
  plan,
  sending,
  settle,
  settleIn,
  shownFor,
  tally,
  takes,
  waitFor,
} from "./upload";

const none = { clashes: [], refused: {} };

describe("plan", () => {
  it("waits on new files, holds a clash for the user and fails what cannot go", () => {
    const items = plan(
      [
        { name: "crate.glb", size: 10 },
        { name: "sky.hdr", size: 10 },
        { name: ".env", size: 1 },
        { name: "huge.glb", size: MAX_FILE + 1 },
        { name: "crate.glb", size: 10 },
      ],
      { clashes: ["sky.hdr"], refused: { ".env": ".env: hidden files are not uploaded" } },
    );
    expect(items.map((item) => item.state)).toEqual(["waiting", "clash", "failed", "failed", "failed"]);
    expect(items[2].lines).toEqual([".env: hidden files are not uploaded"]);
    expect(items[3].lines[0]).toMatch(/larger than 512 MiB/);
    expect(items[4].lines).toEqual(["picked twice"]);
  });
});

describe("extensions", () => {
  const extensions = ["glb", "jsonl", "png"];

  it("skips a dropped file of a kind the server does not add, before anything is sent", () => {
    const items = plan(
      [
        { name: "crate.GLB", size: 1 },
        { name: "notes.docx", size: 1 },
        { name: "Makefile", size: 1 },
        { name: "props.jsonl", size: 1 },
      ],
      none,
      extensions,
    );
    expect(items.map((item) => item.state)).toEqual(["waiting", "skipped", "skipped", "waiting"]);
    expect(items[1].lines).toEqual(["not a kind of file a project takes"]);
    expect(sending(settle(settle(items, "crate.GLB", "added"), "props.jsonl", "added"))).toBe(false);
    expect(tally(settle(settle(items, "crate.GLB", "added"), "props.jsonl", "failed"))).toBe(
      "1 of 4 added, 2 skipped, 1 failed",
    );
  });

  it("skips the app's own file with the server's note, and says only that", () => {
    const own = "Skipped app.jsonl, your app's own file";
    const items = plan([{ name: "app.jsonl", size: 1 }], { ...none, skipped: { "app.jsonl": own } }, extensions);
    expect(items).toEqual([{ name: "app.jsonl", state: "skipped", lines: [own] }]);
    expect(sending(items)).toBe(false);
    expect(tally(items)).toBe(own);
    const both = plan([{ name: "a.docx", size: 1 }, { name: "app.jsonl", size: 1 }], { ...none, skipped: { "app.jsonl": own } }, extensions);
    expect(tally(both)).toBe("Skipped 2 files");
  });

  it("lets every file through until the server has said what it takes", () => {
    expect(takes("notes.docx", null)).toBe(true);
    expect(accept(null)).toBeUndefined();
    expect(accept(extensions)).toBe(".glb,.jsonl,.png");
  });
});

describe("batches", () => {
  it("shows a batch only for the folder it was picked for", () => {
    const batch = { folder: "/lamp", items: plan([{ name: "sky.hdr", size: 1 }], { ...none, clashes: ["sky.hdr"] }) };
    expect(shownFor(batch, "/lamp")).toEqual(batch.items);
    expect(shownFor(batch, "/garden")).toEqual([]);
    expect(shownFor(null, "/lamp")).toEqual([]);
  });

  it("keeps both of two answers that land in either order", () => {
    const start = {
      folder: "/lamp",
      items: plan(
        [
          { name: "a.glb", size: 1 },
          { name: "sky.hdr", size: 1 },
        ],
        { ...none, clashes: ["sky.hdr"] },
      ),
    };
    const drained = (b: typeof start | null) => settleIn(b, "/lamp", "a.glb", "added", ["Added Model 'a_glb'"]);
    const replaced = (b: typeof start | null) => settleIn(b, "/lamp", "sky.hdr", "added", ["Replaced sky.hdr"]);
    const states = (b: typeof start | null) => b?.items.map((item) => item.state);
    expect(states(replaced(drained(start)))).toEqual(["added", "added"]);
    expect(states(drained(replaced(start)))).toEqual(["added", "added"]);
    expect(settleIn(start, "/garden", "a.glb", "added")).toBe(start);
  });

  it("holds a file the busy server refused, keeping a clash one to replace", () => {
    const busy = { ok: false, clash: false, busy: true };
    expect(answered(busy, false)).toBe("held");
    expect(answered(busy, true)).toBe("clash");
    expect(answered({ ok: false, clash: true, busy: false }, false)).toBe("clash");
    expect(answered({ ok: false, clash: false, busy: false }, true)).toBe("failed");
    expect(answered({ ok: true, clash: false, busy: false }, true)).toBe("added");
    const held = settle(plan([{ name: "a.glb", size: 1 }], none), "a.glb", "held");
    expect(next(held)).toBeUndefined();
    expect(tally(held)).toBe("0 of 1 added, 1 to send again");
  });

  it("lets a file be sent again only when nothing is on its way and uploads are open", () => {
    expect(canResend(false, null)).toBe(true);
    expect(canResend(true, null)).toBe(false);
    expect(canResend(false, "Files can be added once the prompt ends")).toBe(false);
  });

  it("holds a prompt and an undo while files are on their way in", () => {
    expect(waitFor(null, false)).toBeNull();
    expect(waitFor(null, true)).toMatch(/being added/);
    expect(waitFor("A prompt is running", true)).toBe("A prompt is running");
  });
});

describe("progress", () => {
  it("sends in order and tallies how it went", () => {
    let items = plan(
      [
        { name: "a.glb", size: 1 },
        { name: "b.txt", size: 1 },
      ],
      none,
    );
    expect(next(items)?.name).toBe("a.glb");
    items = settle(items, "a.glb", "added", ["Added Model 'a_glb'"]);
    expect(next(items)?.name).toBe("b.txt");
    expect(sending(items)).toBe(true);
    items = settle(items, "b.txt", "failed", ["unknown extension"]);
    expect(next(items)).toBeUndefined();
    expect(sending(items)).toBe(false);
    expect(items[0].lines).toEqual(["Added Model 'a_glb'"]);
    expect(tally(items)).toBe("1 of 2 added, 1 failed");
  });
});
