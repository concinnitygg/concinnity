import { describe, expect, it } from "vitest";
import type { AgentStatus, Provider } from "./agent";
import type { Folder } from "./folders";
import { appsFolder, readiness, setupHidden, unfinished } from "./setup";

function provider(id: string, over: Partial<Provider> = {}): Provider {
  return {
    id,
    name: id,
    setup: [],
    offers: { models: [], default_model: null },
    efforts: [],
    found: { path: `/bin/${id}`, version: "1" },
    login: { state: "in", method: "account" },
    ...over,
  };
}

function folder(over: Partial<Folder> = {}): Folder {
  return { id: "a", path: "/home/me/apps", name: "apps", parent: "/home/me", started: true, removable: false, ...over };
}

const READY: AgentStatus = { providers: [provider("claude")], provider: "claude" };

describe("setupHidden", () => {
  it("holds only once the person asked not to be shown it", () => {
    expect(setupHidden(null)).toBe(false);
    expect(setupHidden({ setup_hidden: false })).toBe(false);
    expect(setupHidden({ setup_hidden: true })).toBe(true);
  });
});

describe("readiness", () => {
  it("says what a program lacks", () => {
    expect(readiness(provider("a"))).toBe("ready");
    expect(readiness(provider("a", { found: null, login: null }))).toBe("missing");
    expect(readiness(provider("a", { login: { state: "out" } }))).toBe("signed-out");
    expect(readiness(provider("a", { login: { state: "unknown", why: "no answer" } }))).toBe("unreadable");
  });
});

describe("appsFolder", () => {
  it("is the open folder unless the server started in one unfit", () => {
    const open = folder();
    expect(appsFolder(open, null)).toBe(open);
    expect(appsFolder(open, "This is the top folder of a drive.")).toBeNull();
    expect(appsFolder(null, "This is your home folder.")).toBeNull();
  });

  it("takes a folder added beside the one the server started in", () => {
    const added = folder({ id: "b", started: false });
    expect(appsFolder(added, "This is the top folder of a drive.")).toBe(added);
  });
});

describe("unfinished", () => {
  it("is nothing once a program is ready", () => {
    expect(unfinished(READY)).toEqual([]);
  });

  it("names each step still to do, in order", () => {
    const out: AgentStatus = { providers: [provider("claude", { login: { state: "out" } })], provider: null };
    expect(unfinished(out)).toEqual(["agent"]);
    expect(unfinished(null)).toEqual(["agent"]);
  });

  it("asks for one program that can run, not for every one", () => {
    const status: AgentStatus = {
      providers: [provider("claude"), provider("codex", { found: null, login: null })],
      provider: "claude",
    };
    expect(unfinished(status)).toEqual([]);
  });
});
