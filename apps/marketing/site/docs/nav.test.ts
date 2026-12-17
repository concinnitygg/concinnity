import { describe, expect, it } from "vitest";
import { escapeHtml, navGroups, renderNav } from "./nav.ts";
import { pageFor } from "./pages.ts";

const sources = ["index.md", "tutorials/index.md", "cli.md", "assets/index.md", "assets/Bloom.md", "assets/Mode.md"];
const pages = new Map(sources.map((s) => [s, pageFor(s)]));

const INDEX = `# Assets

- [Bloom](Bloom.md) - Light spilling from bright parts.

## Reference types

- [Mode](Mode.md) - A set of [values](Bloom.md).
`;

describe("navGroups", () => {
  it("lists the published guides, then the asset index by section", () => {
    expect(navGroups(pages, INDEX)).toEqual([
      {
        heading: "Docs",
        links: [
          { label: "Overview", route: "/docs/" },
          { label: "Tutorials", route: "/docs/tutorials/" },
          { label: "Command line", route: "/docs/cli" },
          { label: "Assets", route: "/docs/assets/" },
        ],
      },
      { heading: "Asset types", links: [{ label: "Bloom", route: "/docs/assets/Bloom" }] },
      { heading: "Reference types", links: [{ label: "Mode", route: "/docs/assets/Mode" }] },
    ]);
  });

  it("leaves out a section with no entries", () => {
    const groups = navGroups(pages, "# Assets\n\n## Empty\n");
    expect(groups.map((g) => g.heading)).toEqual(["Docs"]);
  });
});

describe("renderNav", () => {
  it("marks the page shown", () => {
    const html = renderNav([{ heading: "Docs", links: [{ label: "A", route: "/a" }, { label: "B", route: "/b" }] }], "/b");
    expect(html).toBe(
      '<section><h2>Docs</h2><ul><li><a href="/a">A</a></li><li><a href="/b" aria-current="page">B</a></li></ul></section>',
    );
  });
});

describe("escapeHtml", () => {
  it("escapes markup and quotes", () => {
    expect(escapeHtml(`<a href="x">&</a>`)).toBe("&lt;a href=&quot;x&quot;&gt;&amp;&lt;/a&gt;");
  });
});
