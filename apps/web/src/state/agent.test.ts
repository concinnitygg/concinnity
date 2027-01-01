import { describe, expect, it } from "vitest";
import {
  blocked,
  pickedProvider,
  standing,
  nextStep,
  pathsKey,
  withSetting,
  type AgentStatus,
  type Provider,
} from "./agent";

const found: Provider = {
  id: "codex",
  name: "Codex",
  setup: [
    { title: "Install Codex", how: "npm install -g @openai/codex", done: "found" },
    { title: "Sign in", how: "codex login", done: "signed_in" },
  ],
  offers: { models: [], default_model: null },
  efforts: ["low", "high"],
  found: { path: "/bin/codex", version: "0.179.0" },
  login: { state: "in", method: "subscription" },
};
const status: AgentStatus = { providers: [{ ...found, id: "claude", name: "Claude Code" }, found], provider: "codex" };

describe("blocked", () => {
  it("says why no prompt can go, and nothing when one can", () => {
    expect(blocked(null, null, false)).toMatch(/Looking/);
    expect(blocked(status, null, false)).toMatch(/No agent/);
    expect(blocked({ ...status, problem: "agent_workers is 9" }, found, false)).toBe(
      "The agent settings are wrong: agent_workers is 9. Fix them in Settings.",
    );
    expect(blocked(status, { ...found, found: null, login: null }, false)).toBe(
      "Codex is not set up. Next: Install Codex, with npm install -g @openai/codex. Settings walks you through it.",
    );
    expect(blocked(status, { ...found, login: { state: "out" } }, false)).toBe(
      "Codex is not set up. Next: Sign in, with codex login. Settings walks you through it.",
    );
    expect(blocked(status, found, true)).toMatch(/running/);
    expect(blocked(status, found, false)).toBeNull();
  });

  it("says what the server would refuse a prompt for", () => {
    expect(blocked({ ...status, refusal: "/work is read-only" }, found, false)).toBe(
      "No prompt can run here: /work is read-only",
    );
    expect(blocked(status, { ...found, login: { state: "unknown", why: "timed out" } }, false)).toBe(
      "Codex's sign-in could not be read: timed out",
    );
  });
});

describe("standing", () => {
  it("says whether a program can run", () => {
    expect(standing(found)).toBe("Version 0.179.0");
    expect(standing({ ...found, login: { state: "out" } })).toBe("Not signed in");
    expect(standing({ ...found, found: null })).toBe("Not found");
  });
});

describe("withSetting", () => {
  it("sets or clears one setting of one program and keeps the rest", () => {
    const settings = { codex: { path: "/bin/codex", effort: "low" }, claude: { model: "opus" } };
    expect(withSetting(settings, "codex", "effort", "high")).toEqual({
      codex: { path: "/bin/codex", effort: "high" },
      claude: { model: "opus" },
    });
    expect(withSetting(settings, "claude", "model", null)).toEqual({ codex: settings.codex, claude: {} });
    expect(withSetting({}, "claude", "thinking", false)).toEqual({ claude: { thinking: false } });
    expect(withSetting({}, "codex", "path", "/opt/codex")).toEqual({ codex: { path: "/opt/codex" } });
    expect(settings.codex.effort).toBe("low");
  });
});

describe("pathsKey", () => {
  it("changes with a path and with nothing else", () => {
    const settings = { codex: { path: "/bin/codex" } };
    expect(pathsKey(withSetting(settings, "codex", "model", "m"))).toBe(pathsKey(settings));
    expect(pathsKey(withSetting(settings, "codex", "path", null))).not.toBe(pathsKey(settings));
  });
});

describe("nextStep", () => {
  it("is the first step not done, and none once the program can run", () => {
    expect(nextStep({ ...found, found: null, login: null })?.title).toBe("Install Codex");
    expect(nextStep({ ...found, login: { state: "out" } })?.title).toBe("Sign in");
    expect(nextStep(found)).toBeNull();
    expect(nextStep({ ...found, login: { state: "unknown", why: "?" } })).toBeNull();
  });
});

describe("pickedProvider", () => {
  it("is the one picked, else the server's, else the first", () => {
    expect(pickedProvider(null, null)).toBeNull();
    expect(pickedProvider(status, null)?.id).toBe("codex");
    expect(pickedProvider(status, "claude")?.id).toBe("claude");
    expect(pickedProvider(status, "gone")?.id).toBe("claude");
  });
});
