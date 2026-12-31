import { describe, expect, it } from "vitest";
import type { Draft } from "./drafts";
import { GROUPS, MODIFIERS, STARTERS, offered, pickedOf, repicked, sentenceOf, starterOf, toggled, typed, type Picked } from "./starters";

const [racing] = STARTERS;
const none: Picked = { starter: null, modifiers: [] };
const race: Picked = { starter: racing, modifiers: [] };
const modifier = (label: string) => {
  const found = MODIFIERS.find((one) => one.label === label);
  if (!found) throw new Error(`no modifier is called ${label}`);
  return found;
};
const withAll = (picked: Picked, ...labels: string[]) =>
  labels.reduce((now, label) => toggled(now, modifier(label)), picked);
const timed = withAll(race, "Timer");

describe("sentenceOf", () => {
  it("lists after the kind's sentence what it is with", () => {
    expect(sentenceOf(none)).toBe("");
    expect(sentenceOf(race)).toBe("A racing app");
    expect(sentenceOf(timed)).toBe("A racing app with a timer");
    expect(sentenceOf(withAll(timed, "Obstacles", "Music"))).toBe("A racing app with a timer, obstacles and music");
  });

  it("puts where, when and how it is seen first, whatever the order they were picked in", () => {
    const all = withAll(timed, "Behind", "Neon", "Sunset", "Desert");
    expect(sentenceOf(all)).toBe("A racing app in a desert at sunset seen from behind with neon lights and a timer");
  });
});

// `draft` after a press of each of `labels`.
const press = (draft: Draft | undefined, ...labels: string[]) =>
  labels.reduce<Draft | undefined>((now, label) => {
    const picked = pickedOf(now);
    const kind = starterOf(label);
    if (!kind) return repicked(now, toggled(picked, modifier(label)));
    return repicked(now, { starter: picked.starter ? null : kind, modifiers: [] });
  }, draft) ?? { text: "" };
const labelsOf = (draft: Draft) => pickedOf(draft).modifiers;

describe("repicked", () => {
  it("writes the sentence and takes each pick out again", () => {
    const raced = press(undefined, "Racing", "Timer", "Desert", "Music");
    expect(raced.text).toBe("A racing app in a desert with a timer and music");
    expect(press(raced, "Timer").text).toBe("A racing app in a desert with music");
    expect(press(raced, "Timer", "Music", "Desert").text).toBe("A racing app");
    expect(press(raced, "Racing")).toMatchObject({ text: "", starter: undefined, spans: [] });
  });

  it("keeps what was typed round the sentence", () => {
    const made = press(undefined, "Racing", "Timer");
    const own = typed(typed(made, `Hi. ${made.text}`), `Hi. ${made.text} where cars fly`);
    expect(press(own, "Music").text).toBe("Hi. A racing app with a timer and music where cars fly");
    expect(press(own, "Timer").text).toBe("Hi. A racing app where cars fly");
    const after = typed(press(undefined, "Racing"), "A racing app where cars fly");
    expect(press(after, "Racing").text).toBe("where cars fly");
  });

  it("takes picks out of a sentence that was edited elsewhere", () => {
    const made = press(undefined, "Racing", "Desert", "Timer", "Obstacles", "Music");
    const own = typed(made, made.text.replace("racing", "fast racing"));
    expect(press(own, "Timer").text).toBe("A fast racing app in a desert with obstacles and music");
    expect(press(own, "Obstacles").text).toBe("A fast racing app in a desert with a timer and music");
    expect(press(own, "Music").text).toBe("A fast racing app in a desert with a timer and obstacles");
    expect(press(own, "Desert", "Music", "Timer", "Obstacles").text).toBe("A fast racing app");
    expect(press(own, "Racing").text).toBe("A fast racing app");
    const comma = typed(press(undefined, "Racing", "Desert", "Timer"), "A racing app in a desert, a timer");
    expect(press(comma, "Desert").text).toBe("A racing app, a timer");
    const big = typed(made, made.text.replace("a timer", "a big timer"));
    expect(press(big, "Music", "Obstacles").text).toBe("A racing app in a desert with a big timer");
    const bare = typed(press(undefined, "Racing", "Timer"), " with a timer");
    expect(press(bare, "Timer").text).toBe("");
  });

  it("adds to the end of a prompt the person made their own, and takes that out again", () => {
    const own = press({ text: "Fast cars, with a timer that counts up" }, "Racing");
    expect(own.text).toBe("Fast cars, with a timer that counts up");
    const on = press(own, "Timer", "Night");
    expect(on.text).toBe("Fast cars, with a timer that counts up, with a timer, at night");
    // Another of the same group takes its place.
    expect(press(on, "Sunset").text).toBe("Fast cars, with a timer that counts up, with a timer, at sunset");
    expect(press(on, "Timer", "Night").text).toBe(own.text);
  });
});

describe("typed", () => {
  it("lets go only of the picks whose words were changed", () => {
    const made = press(undefined, "Racing", "Desert", "Timer");
    const own = typed(made, "A racing app in a desert with a big timer");
    expect(labelsOf(own)).toEqual(["Desert"]);
    expect(press(own, "Desert").text).toBe("A racing app with a big timer");
    expect(labelsOf(typed(made, `${made.text}s`))).toEqual(["Desert"]);
    expect(labelsOf(typed(made, `${made.text}, please`))).toEqual(["Desert", "Timer"]);
  });

  it("lets go of everything with the text", () => {
    expect(typed(press(undefined, "Racing", "Timer"), "")).toEqual({ text: "" });
  });
});

describe("what is picked", () => {
  it("lets go of a modifier picked twice, and of another of a group that takes one", () => {
    expect(withAll(timed, "Timer")).toEqual(race);
    expect(withAll(race, "Desert", "Timer", "Islands", "Obstacles").modifiers).toEqual(["Timer", "Islands", "Obstacles"]);
  });

  it("offers each modifier for a kind there is, in a group there is", () => {
    const reached = STARTERS.flatMap((starter) => GROUPS.flatMap((group) => offered(starter, group)));
    expect(MODIFIERS.filter((one) => !reached.includes(one))).toEqual([]);
    const ids = STARTERS.map((one) => one.id);
    expect(MODIFIERS.flatMap((one) => one.kinds ?? []).filter((id) => !ids.includes(id))).toEqual([]);
  });

  it("finds a starter by its label alone", () => {
    expect(starterOf("Racing")).toBe(racing);
    expect(starterOf("Chess")).toBeNull();
    expect(starterOf(undefined)).toBeNull();
  });
});
