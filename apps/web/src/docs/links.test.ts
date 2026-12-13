import { describe, expect, it } from "vitest";
import { resolveDocLink, stripMarker, topicOf } from "./links";

describe("resolveDocLink", () => {
  it("turns a page's file into its topic's route", () => {
    expect(resolveDocLink("DirectionalLight.md")).toEqual({ to: "/docs/DirectionalLight" });
    expect(resolveDocLink("assets/AppConfig.md")).toEqual({ to: "/docs/AppConfig" });
    expect(resolveDocLink("../cli.md#concinnity-mcp")).toEqual({ to: "/docs/cli#concinnity-mcp" });
    expect(resolveDocLink("index.md")).toEqual({ to: "/docs/assets" });
  });

  it("leaves anchors in place and sends other sites to a new tab", () => {
    expect(resolveDocLink("#sessions")).toEqual({ to: "#sessions" });
    expect(resolveDocLink("https://example.com/x.md")).toEqual({ external: true });
    expect(resolveDocLink(undefined)).toEqual({});
  });
});

describe("topicOf", () => {
  it("names the route's topic, or the index", () => {
    expect(topicOf("/docs/PointLight")).toBe("PointLight");
    expect(topicOf("/docs/")).toBe("assets");
    expect(topicOf("/docs")).toBe("assets");
    expect(topicOf("/docs/Point%20Light")).toBe("Point Light");
    expect(topicOf("/docs/%")).toBe("%");
  });
});

describe("stripMarker", () => {
  it("drops the generated marker only", () => {
    expect(stripMarker("<!-- Auto-generated - do not edit. -->\n\n# Prop\n")).toBe("# Prop\n");
    expect(stripMarker("# Prop\n<!-- kept -->")).toBe("# Prop\n<!-- kept -->");
  });
});
