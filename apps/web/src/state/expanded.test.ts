import { describe, expect, it } from "vitest";
import { NONE_EXPANDED, isExpanded, toggled, wentTo, type Expanded } from "./expanded";

const shown = (expanded: Expanded) => ["a", "b", "c"].filter((app) => isExpanded(expanded, app));

describe("the expanded applications", () => {
  it("are the one opened last, also on the home page", () => {
    const a = wentTo(NONE_EXPANDED, "a");
    expect(shown(a)).toEqual(["a"]);
    expect(shown(wentTo(a, null))).toEqual(["a"]);
    expect(shown(wentTo(a, "b"))).toEqual(["b"]);
  });

  it("are those expanded by hand too, whatever is opened", () => {
    const both = wentTo(toggled(wentTo(NONE_EXPANDED, "a"), "b"), "c");
    expect(shown(both)).toEqual(["b", "c"]);
    expect(shown(wentTo(wentTo(both, "b"), "a"))).toEqual(["a", "b"]);
    expect(shown(toggled(both, "b"))).toEqual(["c"]);
  });

  it("have the open one back when it was collapsed and is opened again", () => {
    const shut = toggled(wentTo(NONE_EXPANDED, "a"), "a");
    expect(shown(shut)).toEqual([]);
    expect(shown(wentTo(wentTo(shut, null), "a"))).toEqual(["a"]);
  });
});
