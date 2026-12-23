import { describe, expect, it } from "vitest";
import { groupsOf, type Asset } from "./assets";

const asset = (type: string, id: string, area: string | null = null): Asset => ({
  type,
  id,
  named: !id.includes("#"),
  shows: null,
  area,
  file: "assets/arena.jsonl",
});

const labels = (assets: Asset[], search?: string) =>
  groupsOf(assets, search).map(({ name, parts }) => [name, ...parts.flatMap(({ rows }) => rows.map((row) => row.label))]);

describe("groupsOf", () => {
  it("lists the groups that have assets in one order, with a type it does not know last", () => {
    const assets = [asset("Newest", "a"), asset("Material", "b"), asset("SpotLight", "c"), asset("PointLight", "d")];
    expect(labels(assets)).toEqual([
      ["Lights", "c", "d"],
      ["Materials", "b"],
      ["Other", "a"],
    ]);
  });

  it("calls an asset by its name in its area, in full where two share it", () => {
    const assets = [asset("Model", "car.body", "car"), asset("Model", "car.wheel", "car"), asset("Model", "van.body", "van")];
    expect(labels(assets)).toEqual([["Models", "car.body", "wheel", "van.body"]]);
  });

  it("calls one with no name by what it shows, its type when alone, or its label", () => {
    const shown = { ...asset("Prop", "Prop#0", "car"), shows: "car.body" };
    expect(labels([shown, asset("AppConfig", "AppConfig#0")])).toEqual([
      ["Props", "body"],
      ["App settings", "AppConfig"],
    ]);
    expect(labels([asset("Behavior", "Behavior#0"), asset("Behavior", "Behavior#1")])).toEqual([
      ["Behaviors", "Behavior#0", "Behavior#1"],
    ]);
  });

  it("splits a long group by area", () => {
    const many = (area: string, n: number) => Array.from({ length: n }, (_, i) => asset("Mesh", `${area}.m${i}`, area));
    expect(groupsOf([...many("car", 6), ...many("van", 6)])[0].parts).toHaveLength(1);
    expect(groupsOf(many("car", 13))[0].parts).toHaveLength(1);
    const [meshes] = groupsOf([...many("car", 7), ...many("van", 6)]);
    expect(meshes.count).toBe(13);
    expect(meshes.parts.map(({ area, rows }) => [area, rows.length, rows[0].label])).toEqual([
      ["car", 7, "m0"],
      ["van", 6, "m0"],
    ]);
  });

  it("finds assets by any part of their name, whatever its case", () => {
    const assets = [asset("Prop", "track.Coin", "track"), asset("Material", "gold"), asset("Mesh", "track.coin", "track")];
    expect(labels(assets, " coin ")).toEqual([
      ["Props", "Coin"],
      ["Meshes", "coin"],
    ]);
    expect(groupsOf(assets, "tree")).toEqual([]);
  });
});
