// The docs site: the pages it publishes from the user docs folder, each rendered
// into the page template beside the shared sidebar.

import { readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { resolveLink } from "./links.ts";
import { navGroups, type NavGroup, renderNav } from "./nav.ts";
import { ASSET_INDEX, isPublished, type Page, pageFor } from "./pages.ts";
import { renderMarkdown, stripMarker } from "./render.ts";
import { fillTemplate } from "./template.ts";

/** The user docs folder: the files it holds, and each one's text. */
export interface Sources {
  /** Every file, `/`-separated and relative to the folder. */
  list(): string[];
  read(source: string): string;
}

export interface Site {
  pages: Page[];
  bySource: ReadonlyMap<string, Page>;
  nav: NavGroup[];
  sources: Sources;
}

/** The site `sources` publish. */
export function loadSite(sources: Sources): Site {
  const pages = sources.list().filter(isPublished).sort().map(pageFor);
  const bySource = new Map(pages.map((page) => [page.source, page]));
  const assetIndex = bySource.has(ASSET_INDEX) ? sources.read(ASSET_INDEX) : "";
  return { pages, bySource, nav: navGroups(bySource, assetIndex), sources };
}

/** The markdown the site serves for `page`. */
export function markdownOf(site: Site, page: Page): string {
  return stripMarker(site.sources.read(page.source));
}

/** `page` as a whole HTML document, built into `template`. */
export function renderPage(site: Site, page: Page, template: string): string {
  const rendered = renderMarkdown(markdownOf(site, page), (href) => resolveLink(href, page.source, site.bySource));
  return fillTemplate(template, {
    title: rendered.title,
    summary: rendered.summary,
    route: page.route,
    markdownRoute: page.markdownRoute,
    nav: renderNav(site.nav, page.route),
    article: rendered.html,
  });
}

/** The user docs folder at `root` on disk. */
export function folderSources(root: string): Sources {
  return {
    list: () =>
      readdirSync(root, { recursive: true, withFileTypes: true })
        .filter((entry) => entry.isFile())
        .map((entry) => join(entry.parentPath, entry.name).slice(root.length + 1).replaceAll("\\", "/")),
    read: (source) => readFileSync(join(root, source), "utf8"),
  };
}
