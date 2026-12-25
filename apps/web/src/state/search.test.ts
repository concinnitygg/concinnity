import { describe, expect, it } from "vitest";
import type { Asset } from "./assets";
import { MOST, find, isSearchKey, stepped, type Searched } from "./search";
import type { Field } from "./settings";

function asset(type: string, id: string): Asset {
  return { type, id, named: true, shows: null, area: null, file: "app.jsonl" };
}

function field(name: string, label: string, tab: string): Field {
  return { name, label, description: "", kind: { type: "flag" }, unset: "", live: true, tab, scope: "user", role: "own" };
}

const SEARCHED: Searched = {
  folder: { id: "f1", name: "Games" },
  apps: [
    { name: "Meadow", file: "assets/app.jsonl", preview: null },
    { name: "Lighthouse", file: "assets/lighthouse.jsonl", preview: null },
  ],
  app: { name: "Meadow", file: "assets/app.jsonl", preview: null },
  assets: [asset("PointLight", "sun_light"), asset("PointLight", "lamp"), asset("Material", "lighting_grade")],
  tabs: [
    { id: "general", title: "General" },
    { id: "apps", title: "Apps" },
  ],
  fields: [field("theme", "Light or dark theme", "general"), field("port", "Port", "general")],
};

const labels = (typed: string, searched = SEARCHED) =>
  find(typed, searched).map(({ name, hits }) => [name, hits.map((hit) => hit.label)]);

describe("find", () => {
  it("lists the applications and the settings' tabs with nothing typed", () => {
    expect(labels("  ")).toEqual([
      ["Apps", ["Meadow", "Lighthouse"]],
      ["Settings", ["General", "Apps"]],
    ]);
  });

  it("groups what holds the text, whatever its case, and leaves out a group with none", () => {
    expect(labels("LIGHT")).toEqual([
      ["Apps", ["Lighthouse"]],
      ["Assets in Meadow", ["lighting_grade", "sun_light"]],
      ["Settings", ["Light or dark theme"]],
    ]);
    expect(labels("lamp")).toEqual([["Assets in Meadow", ["lamp"]]]);
    expect(labels("nothing has this")).toEqual([]);
  });

  it("says where each match is and what opening it does", () => {
    const [apps, assets, settings] = find("light", SEARCHED);
    expect(apps.hits[0]).toMatchObject({ at: 0, hint: "Games", target: { go: "/app/f1/assets%2Flighthouse.jsonl" } });
    expect(assets.hits[1]).toMatchObject({ at: 4, hint: "Lights", target: { filter: "sun_light" } });
    expect(settings.hits[0]).toMatchObject({ at: 0, hint: "General", target: { go: "/settings/general" } });
  });

  it("searches no assets without an open application, and no applications without a folder", () => {
    expect(labels("light", { ...SEARCHED, app: null, folder: null })).toEqual([["Settings", ["Light or dark theme"]]]);
  });

  it("puts a name that starts with the text first, then a word that does, and lists no more than the most", () => {
    const many = Array.from({ length: MOST + 4 }, (_, i) => asset("Prop", `rock${i}`));
    const assets = [...many, asset("Prop", "big rock"), asset("Prop", "bedrock"), asset("Prop", "rock")];
    const [group] = find("rock", { ...SEARCHED, assets });
    expect(group.hits).toHaveLength(MOST);
    expect(group.more).toBe(assets.length - MOST);
    expect(group.hits[0].label).toBe("rock0");
    const [few] = find("rock", { ...SEARCHED, assets: assets.slice(MOST + 2) });
    expect(few.hits.map((hit) => hit.label)).toEqual(["rock10", "rock11", "rock", "big rock", "bedrock"]);
    expect(few.more).toBe(0);
  });

  it("lists every application with nothing typed", () => {
    const apps = Array.from({ length: MOST + 3 }, (_, i) => ({ name: `App ${i}`, file: `${i}.jsonl`, preview: null }));
    const [group] = find("", { ...SEARCHED, apps });
    expect(group.hits).toHaveLength(MOST + 3);
    expect(group.more).toBe(0);
  });
});

describe("stepped", () => {
  it("goes round at the ends", () => {
    expect(stepped(0, -1, 3)).toBe(2);
    expect(stepped(2, 1, 3)).toBe(0);
    expect(stepped(0, 1, 0)).toBe(0);
  });
});

describe("isSearchKey", () => {
  const key = { key: "k", metaKey: false, ctrlKey: false, altKey: false, shiftKey: false };

  it("is Cmd+K on a Mac and Ctrl+K elsewhere", () => {
    expect(isSearchKey({ ...key, metaKey: true }, true)).toBe(true);
    expect(isSearchKey({ ...key, key: "K", ctrlKey: true }, false)).toBe(true);
    // Ctrl+K on a Mac cuts to the end of the line in a text field.
    expect(isSearchKey({ ...key, ctrlKey: true }, true)).toBe(false);
    expect(isSearchKey({ ...key, metaKey: true }, false)).toBe(false);
    expect(isSearchKey({ ...key, metaKey: true, shiftKey: true }, true)).toBe(false);
    expect(isSearchKey({ ...key, key: "j", metaKey: true }, true)).toBe(false);
  });
});
