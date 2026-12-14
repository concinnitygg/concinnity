import { describe, expect, it } from "vitest";
import { fillTemplate, type PageFields } from "./template.ts";

const TEMPLATE = `<head><title>Docs</title><!--docs:head--></head>
<nav><!--docs:nav--></nav><main><!--docs:article--></main>`;

const PAGE: PageFields = {
  title: "Bloom",
  summary: 'Light "spilling" softly.',
  route: "/docs/assets/Bloom",
  markdownRoute: "/docs/assets/Bloom.md",
  nav: "<ul></ul>",
  article: "<h1>Bloom</h1>",
};

describe("fillTemplate", () => {
  const html = fillTemplate(TEMPLATE, PAGE);

  it("titles the page", () => {
    expect(html).toContain("<title>Bloom | Concinnity docs</title>");
  });

  it("describes the page and links its address and markdown", () => {
    expect(html).toContain('<meta name="description" content="Light &quot;spilling&quot; softly." />');
    expect(html).toContain('<link rel="canonical" href="https://concinnity.gg/docs/assets/Bloom" />');
    expect(html).toContain('<link rel="alternate" type="text/markdown" href="/docs/assets/Bloom.md" />');
  });

  it("places the sidebar and the article under its toolbar", () => {
    expect(html).toContain("<nav><ul></ul></nav>");
    expect(html).toMatch(/<main><div class="doc-toolbar">.*data-copy-page="\/docs\/assets\/Bloom.md".*<\/div><h1>Bloom<\/h1><\/main>/);
  });

  it("refuses a template without a marker", () => {
    expect(() => fillTemplate("<title>Docs</title>", PAGE)).toThrow(/docs:head/);
  });
});
