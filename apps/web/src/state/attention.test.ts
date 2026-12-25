import { describe, expect, it } from "vitest";
import type { AgentStatus, Provider } from "./agent";
import { attention } from "./attention";

const provider = (id: string, found: boolean): Provider => ({
  id,
  name: id,
  setup: [{ title: "Install it", how: "its installer", done: "found" }],
  offers: { models: [], default_model: null },
  efforts: [],
  found: found ? { path: `/bin/${id}`, version: "1" } : null,
  login: found ? { state: "in", method: "key" } : null,
});

const STATUS: AgentStatus = { providers: [provider("ready", true), provider("absent", false)], provider: "ready" };

describe("attention", () => {
  it("asks for none while all is well or the agent is not read yet", () => {
    expect(attention("live", STATUS, null)).toBeNull();
    expect(attention("connecting", null, null)).toBeNull();
  });

  it("puts a lost server before the agent", () => {
    expect(attention("lost", STATUS, "absent")).toMatchObject({ level: "error", tab: "computer" });
  });

  it("points at the agent tab when the picked program cannot run", () => {
    expect(attention("live", STATUS, "absent")).toMatchObject({ level: "warn", tab: "agent" });
    expect(attention("live", { ...STATUS, problem: "no such model" }, null)).toMatchObject({ tab: "agent" });
  });

  it("says nothing of a folder no prompt can run in", () => {
    expect(attention("live", { ...STATUS, refusal: "it is read-only" }, null)).toBeNull();
  });
});
