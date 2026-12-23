import { describe, expect, it } from "vitest";
import { GROUPS, MODIFIERS, STARTERS, offered, retold, sentenceOf, starterOf, toggled, withStarter, type Picked } from "./starters";

const [racing, platformer] = STARTERS;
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

describe("retold", () => {
  const text = (text: string, from: Picked, to: Picked) => retold({ text, added: [] }, from, to).text;

  it("puts the sentence picked in an empty prompt", () => {
    expect(text("", none, race)).toBe("A racing app");
    expect(text("  ", race, timed)).toBe("A racing app with a timer");
  });

  it("rewrites a sentence nobody has touched", () => {
    expect(text("A racing app", race, timed)).toBe("A racing app with a timer");
    expect(text("A racing app with a timer", timed, race)).toBe("A racing app");
    expect(text("A racing app", race, withStarter(race, platformer))).toBe("A platformer");
  });

  it("keeps what was typed after the sentence", () => {
    const typed = "A racing app where cars fly";
    expect(text(typed, race, timed)).toBe("A racing app with a timer where cars fly");
    expect(text(typed, race, withStarter(race, platformer))).toBe("A platformer where cars fly");
    expect(text("A racing apple", race, timed)).toBe("A racing apple, with a timer");
  });

  it("adds to the end of a prompt the person made their own, and takes that out again", () => {
    const own = { text: "Fast cars on ice", added: [] };
    expect(retold(own, none, race)).toEqual(own);
    const more = retold(own, race, timed);
    expect(more).toEqual({ text: "Fast cars on ice, with a timer", added: ["Timer"] });
    expect(retold(more, timed, race)).toEqual(own);
  });

  it("never takes out the person's own words for a modifier", () => {
    const own = { text: "Cars, with a timer that counts up", added: [] };
    const on = retold(own, race, timed);
    expect(on.text).toBe("Cars, with a timer that counts up, with a timer");
    expect(retold(on, timed, race)).toEqual(own);
    // Picked while the prompt was the sentence, then the sentence was typed
    // over: nothing was added, so nothing goes.
    const typed = { text: "Cars, with a timer", added: [] };
    expect(retold(typed, timed, race)).toEqual(typed);
  });

  it("adds words that join a sentence as they are", () => {
    const own = { text: "Fast cars", added: [] };
    const night = withAll(race, "Night");
    const on = retold(own, race, night);
    expect(on).toEqual({ text: "Fast cars, at night", added: ["Night"] });
    // Another of the same group takes its place.
    expect(retold(on, night, withAll(night, "Sunset"))).toEqual({ text: "Fast cars, at sunset", added: ["Sunset"] });
  });

  it("adds no modifier the end of the prompt already says", () => {
    const own = { text: "Cars on ice with a Timer ", added: [] };
    const on = retold(own, race, timed);
    expect(on).toEqual(own);
    expect(retold(on, timed, race)).toEqual(own);
  });
});

describe("what is picked", () => {
  it("adds a modifier the prompt only ends a longer word with", () => {
    const world = starterOf("Explore a world");
    const dry = { starter: world, modifiers: [] };
    const wet = { starter: world, modifiers: ["Water"] };
    expect(retold({ text: "A city underwater", added: [] }, dry, wet)).toEqual({
      text: "A city underwater, with water",
      added: ["Water"],
    });
    expect(retold({ text: "Un caf\u00e9water", added: [] }, dry, wet)).toEqual({
      text: "Un caf\u00e9water, with water",
      added: ["Water"],
    });
    const own = { text: "A city by the water", added: [] };
    expect(retold(own, dry, wet)).toEqual(own);
  });

  it("lets go of a modifier picked twice, and of another of a group that takes one", () => {
    expect(withAll(timed, "Timer")).toEqual(race);
    expect(withAll(race, "Desert", "Timer", "Islands", "Obstacles").modifiers).toEqual(["Timer", "Islands", "Obstacles"]);
  });

  it("keeps only the modifiers the new kind offers too", () => {
    const both = withAll(timed, "Small planet");
    expect(withStarter(both, platformer).modifiers).toEqual(["Timer"]);
    const evening = withAll(timed, "Sunset");
    const moved = withStarter(evening, platformer);
    expect(retold({ text: sentenceOf(evening), added: [] }, evening, moved).text).toBe("A platformer at sunset with a timer");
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
