import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { folderSources, loadSite, markdownOf, renderPage, type Sources } from "./site.ts";

const MARKER = "<!-- Auto-generated - do not edit. -->\n\n";

function memory(files: Record<string, string>): Sources {
  return {
    list: () => Object.keys(files),
    read: (source) => files[source],
  };
}

const sources = memory({
  "index.md": "# Docs\n\nStart with [Bloom](assets/Bloom.md).\n",
  "logo.png": "png",
  "assets/index.md": `${MARKER}# Assets\n\n- [Bloom](Bloom.md) - Glow.\n`,
  "assets/Bloom.md": `${MARKER}# Bloom\n\nGlow. See the [spec](../../internals/spec/README.md).\n`,
});

const TEMPLATE =
  '<title></title><!--docs:head--><nav class="topnav"><a href="/docs/">Docs</a></nav><nav><!--docs:nav--></nav><main><!--docs:article--></main>';

describe("loadSite", () => {
  it("publishes only the markdown pages and lists the assets", () => {
    const site = loadSite(sources);
    expect(site.pages.map((page) => page.source)).toEqual(["assets/Bloom.md", "assets/index.md", "index.md"]);
    expect(site.nav.map((group) => group.heading)).toEqual(["Docs", "Asset types"]);
  });
});

describe("markdownOf", () => {
  it("serves a page without its generated marker", () => {
    const site = loadSite(sources);
    expect(markdownOf(site, site.bySource.get("assets/Bloom.md")!)).toBe(
      "# Bloom\n\nGlow. See the [spec](../../internals/spec/README.md).\n",
    );
  });
});

describe("renderPage", () => {
  it("builds the page into the template with its links resolved", () => {
    const site = loadSite(sources);
    const html = renderPage(site, site.bySource.get("assets/Bloom.md")!, TEMPLATE);
    expect(html).toContain("<title>Bloom | Concinnity docs</title>");
    expect(html).toContain('<a href="/docs/assets/Bloom" aria-current="page">Bloom</a>');
    expect(html).toContain('href="https://github.com/concinnitygg/concinnity/blob/main/docs/internals/spec/README.md"');
  });
});

describe("folderSources", () => {
  let root = "";
  afterEach(() => rmSync(root, { recursive: true, force: true }));

  it("lists every file under the folder by its relative path", () => {
    root = mkdtempSync(join(tmpdir(), "docs-"));
    mkdirSync(join(root, "assets"));
    writeFileSync(join(root, "cli.md"), "# Command line\n");
    writeFileSync(join(root, "assets", "Bloom.md"), "# Bloom\n");
    const folder = folderSources(root);
    expect(folder.list().sort()).toEqual(["assets/Bloom.md", "cli.md"]);
    expect(folder.read("cli.md")).toBe("# Command line\n");
  });
});
