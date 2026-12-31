import { describe, expect, it } from "vitest";
import { REPOSITORY_BLOB, resolveLink } from "./links.ts";
import { pageFor } from "./pages.ts";

const pages = new Map(["cli.md", "assets/index.md", "assets/Bloom.md"].map((s) => [s, pageFor(s)]));

describe("resolveLink", () => {
  it("leaves external and in-page links as written", () => {
    for (const href of ["https://example.com/a.md", "mailto:x@example.com", "//cdn.example.com", "#fields"]) {
      expect(resolveLink(href, "assets/Bloom.md", pages)).toBe(href);
    }
  });

  it("turns a published file into its page, keeping the heading", () => {
    expect(resolveLink("Bloom.md", "assets/index.md", pages)).toBe("/docs/assets/Bloom");
    expect(resolveLink("assets/Bloom.md#knee", "cli.md", pages)).toBe("/docs/assets/Bloom#knee");
    expect(resolveLink("../cli.md#cn-mcp", "assets/Bloom.md", pages)).toBe("/docs/cli#cn-mcp");
    expect(resolveLink("index.md", "assets/Bloom.md", pages)).toBe("/docs/assets/");
  });

  it("sends any other file to GitHub", () => {
    expect(resolveLink("logo.png", "cli.md", pages)).toBe(`${REPOSITORY_BLOB}/docs/user/logo.png`);
    expect(resolveLink("../internals/spec/README.md#ecs", "cli.md", pages)).toBe(
      `${REPOSITORY_BLOB}/docs/internals/spec/README.md#ecs`,
    );
    expect(resolveLink("../../README.md", "cli.md", pages)).toBe(`${REPOSITORY_BLOB}/README.md`);
  });
});
