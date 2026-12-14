import { describe, expect, it } from "vitest";
import { renderMarkdown, stripMarker } from "./render.ts";

describe("stripMarker", () => {
  it("drops the comment a generated page opens with", () => {
    expect(stripMarker("<!-- Auto-generated - do not edit. -->\n\n# Bloom\n")).toBe("# Bloom\n");
  });

  it("leaves a hand-written page as it is", () => {
    expect(stripMarker("# Install\n")).toBe("# Install\n");
  });
});

describe("renderMarkdown", () => {
  it("takes the first top-level heading as the title", () => {
    const { title } = renderMarkdown("# The `cn` tool\n\n## Usage\n\n# Later\n", (href) => href);
    expect(title).toBe("The cn tool");
  });

  it("takes the first paragraph, on one line, as the summary", () => {
    const { summary } = renderMarkdown("# Bloom\n\nLight from the\n[brightest](a.md) parts.\n\nMore.\n", (h) => h);
    expect(summary).toBe("Light from the brightest parts.");
  });

  it("gives headings ids and rewrites links", () => {
    const { html } = renderMarkdown("## `cn mcp`\n\nSee [Bloom](Bloom.md).\n", (href) => `/x/${href}`);
    expect(html).toContain('<h2 id="cn-mcp"><code>cn mcp</code></h2>');
    expect(html).toContain('<a href="/x/Bloom.md">Bloom</a>');
  });

  it("renders tables and drops raw HTML", () => {
    const { html } = renderMarkdown("<!-- note -->\n<script>x</script>\n\n| a |\n| - |\n| 1 |\n", (h) => h);
    expect(html).toContain("<table>");
    expect(html).not.toContain("script");
    expect(html).not.toContain("note");
  });
});
