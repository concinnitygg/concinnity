import { describe, expect, it } from "vitest";
import type { Provider } from "./agent";
import { choiceOf, effortsOf, levelName, modelNamed, pickedLabel, search, speedsOf, switchesThinking, type Level, type Model } from "./models";

const level = (id: string, name: string | null = null): Level => ({ id, name, about: null });

const model = (id: string, name: string, over: Partial<Model> = {}): Model => ({
  id,
  full: null,
  name,
  about: "",
  older: false,
  efforts: [level("low"), level("xhigh")],
  effort: null,
  speeds: [],
  speed: null,
  thinking: false,
  ...over,
});

const big = model("big", "Big 5", { full: "big-5", about: "For hard work", speeds: [level("priority", "Fast")] });
const small = model("small", "Small 4", { efforts: [], thinking: true });
const claude: Provider = {
  id: "claude",
  name: "Claude Code",
  setup: [],
  offers: { models: [big, small], default_model: "big" },
  efforts: ["low", "max"],
  found: null,
  login: null,
};

describe("modelNamed", () => {
  it("finds a model by either name, and the default for none", () => {
    expect(modelNamed(claude, "big-5")).toBe(big);
    expect(modelNamed(claude, null)).toBe(big);
    expect(modelNamed(claude, "other")).toBeNull();
    expect(modelNamed({ ...claude, offers: { models: [big], default_model: null } }, null)).toBeNull();
  });
});

describe("choiceOf", () => {
  it("keeps what the model takes and leaves out the rest", () => {
    const kept = { effort: "xhigh", speed: "priority", thinking: false };
    expect(choiceOf(claude, kept)).toEqual({ model: null, effort: "xhigh", speed: "priority", thinking: null });
    expect(choiceOf(claude, { ...kept, model: "small" })).toEqual({
      model: "small",
      effort: null,
      speed: null,
      thinking: false,
    });
  });

  it("lets a model the program does not list take any of its efforts", () => {
    expect(effortsOf(claude, "other").map((e) => e.id)).toEqual(["low", "max"]);
    expect(choiceOf(claude, { model: "other", effort: "max" }).effort).toBe("max");
  });
});

describe("a program that could not list its models", () => {
  it("keeps every option set, and shows it so it can be unset", () => {
    const unread = { ...claude, offers: { models: [], default_model: null } };
    const choice = choiceOf(unread, { effort: "max", speed: "fast", thinking: false });
    expect(choice).toEqual({ model: null, effort: "max", speed: "fast", thinking: false });
    expect(speedsOf(unread, choice).map((s) => s.id)).toEqual(["fast"]);
    expect(switchesThinking(unread, choice)).toBe(true);
    expect(pickedLabel(unread, choice).options).toBe("Max, Fast, No thinking");
  });
});

describe("search", () => {
  const newer = model("big-5.6", "Big 5.6");
  const older = { ...big, older: true };
  const find = (models: Model[], typed: string) => {
    const { current, older, enter } = search(models, typed, false);
    return { shown: [...current, ...older], enter };
  };

  it("finds every word in a model's names or description", () => {
    expect(find([big, small], "HARD big").shown).toEqual([big]);
    expect(find([big, small], " ")).toEqual({ shown: [big, small], enter: null });
    expect(find([big, small], "medium")).toEqual({ shown: [], enter: "medium" });
  });

  it("has Enter pick the first model shown, one named in full before others", () => {
    expect(find([older, newer], "bi")).toEqual({ shown: [newer, older], enter: "big-5.6" });
    expect(find([newer, older], "Big  5")).toEqual({ shown: [older, newer], enter: older.id });
    expect(search([newer, older], "big 5", false).current).toEqual([older, newer]);
  });

  it("offers what was typed as a name unless a model has it", () => {
    const naming = (typed: string) => search([big], typed, false).naming;
    expect(["big", "Big 5", "big-5", " "].map(naming)).toEqual([false, false, false, false]);
    expect(naming("bi")).toBe(true);
  });

  it("keeps a whole list as it is, and Enter names a model", () => {
    expect(search([newer, big], "Big 5", true)).toEqual({ current: [newer, big], older: [], naming: false, enter: big.id });
    expect(search([newer, big], "big-7", true).enter).toBe("big-7");
  });
});

describe("pickedLabel", () => {
  it("names the model that runs and the options picked for it", () => {
    const choice = { model: null, effort: "xhigh", speed: "priority", thinking: null };
    expect(pickedLabel(claude, choice)).toEqual({ model: "Big 5", options: "Extra high, Fast" });
    const quiet = { model: "small", effort: null, speed: null, thinking: false };
    expect(pickedLabel(claude, quiet)).toEqual({ model: "Small 4", options: "No thinking" });
    const unread = { ...claude, offers: { models: [], default_model: null } };
    expect(pickedLabel(unread, { ...quiet, model: null, thinking: null }).model).toBe("Claude Code");
    expect(levelName(level("max"))).toBe("Max");
  });
});
