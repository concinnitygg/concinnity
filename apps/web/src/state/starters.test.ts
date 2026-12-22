import { describe, expect, it } from "vitest";
import { STARTERS, retold, sentenceOf, starterOf, toggled, withStarter, type Picked } from "./starters";

const [racing, platformer] = STARTERS;
const none: Picked = { starter: null, extras: [] };
const race: Picked = { starter: racing, extras: [] };
const timed = toggled(race, "a timer");

describe("sentenceOf", () => {
  it("joins the extras to the kind's sentence as a list", () => {
    expect(sentenceOf(none)).toBe("");
    expect(sentenceOf(race)).toBe("A racing app");
    expect(sentenceOf(timed)).toBe("A racing app with a timer");
    const three = toggled(toggled(timed, "obstacles"), "neon lights");
    expect(sentenceOf(three)).toBe("A racing app with a timer, obstacles and neon lights");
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
    expect(text("A racing app", race, none)).toBe("");
  });

  it("keeps what was typed after the sentence", () => {
    const typed = "A racing app where cars fly";
    expect(text(typed, race, timed)).toBe("A racing app with a timer where cars fly");
    expect(text(typed, race, none)).toBe("where cars fly");
    expect(text("A racing apple", race, timed)).toBe("A racing apple, with a timer");
  });

  it("adds to the end of a prompt the person made their own, and takes that out again", () => {
    const own = { text: "Fast cars on ice", added: [] };
    expect(retold(own, none, race)).toEqual(own);
    const more = retold(own, race, timed);
    expect(more).toEqual({ text: "Fast cars on ice, with a timer", added: ["a timer"] });
    expect(retold(more, timed, race)).toEqual(own);
  });

  it("never takes out the person's own words for an extra", () => {
    const own = { text: "Cars, with a timer that counts up", added: [] };
    const on = retold(own, race, timed);
    expect(on.text).toBe("Cars, with a timer that counts up, with a timer");
    expect(retold(on, timed, race)).toEqual(own);
    // Picked while the prompt was the sentence, then the sentence was typed
    // over: nothing was added, so nothing goes.
    const typed = { text: "Cars, with a timer", added: [] };
    expect(retold(typed, timed, race)).toEqual(typed);
  });

  it("adds no extra the end of the prompt already says", () => {
    const own = { text: "Cars on ice with a Timer ", added: [] };
    const on = retold(own, race, timed);
    expect(on).toEqual(own);
    expect(retold(on, timed, race)).toEqual(own);
  });
});

describe("what is picked", () => {
  it("adds an extra the prompt only ends a longer word with", () => {
    const world = starterOf("Explore a world");
    const dry = { starter: world, extras: [] };
    const wet = { starter: world, extras: ["water"] };
    expect(retold({ text: "A city underwater", added: [] }, dry, wet)).toEqual({
      text: "A city underwater, with water",
      added: ["water"],
    });
    expect(retold({ text: "Un caf\u00e9water", added: [] }, dry, wet)).toEqual({
      text: "Un caf\u00e9water, with water",
      added: ["water"],
    });
    const own = { text: "A city by the water", added: [] };
    expect(retold(own, dry, wet)).toEqual(own);
  });

  it("lets go of an extra picked twice", () => {
    expect(toggled(timed, "a timer")).toEqual(race);
  });

  it("keeps only the extras the new kind offers too", () => {
    const both = toggled(timed, "obstacles");
    expect(withStarter(both, platformer).extras).toEqual(["a timer"]);
    expect(withStarter(both, null).extras).toEqual([]);
  });

  it("finds a starter by its label alone", () => {
    expect(starterOf("Racing")).toBe(racing);
    expect(starterOf("Chess")).toBeNull();
    expect(starterOf(undefined)).toBeNull();
  });
});
