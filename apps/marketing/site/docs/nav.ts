// The sidebar every docs page shows: the guides and references, then every
// asset type as the asset index lists them.

import { resolveLink } from "./links.ts";
import { ASSET_INDEX, type Page } from "./pages.ts";

export interface NavLink {
  label: string;
  route: string;
}

export interface NavGroup {
  heading: string;
  links: NavLink[];
}

const GUIDES: readonly [string, string][] = [
  ["index.md", "Overview"],
  ["install.md", "Install"],
  ["tutorials/index.md", "Tutorials"],
  ["cli.md", "Command line"],
  ["api.md", "API"],
  ["settings.md", "Settings"],
  [ASSET_INDEX, "Assets"],
];

/**
 * The sidebar's groups: the published guides, then the entries of the asset
 * index `assetIndex`, its list under its title as "Asset types" and each list
 * under a later heading as a group of that name.
 */
export function navGroups(pages: ReadonlyMap<string, Page>, assetIndex: string): NavGroup[] {
  const guides = GUIDES.flatMap(([source, label]) => {
    const page = pages.get(source);
    return page ? [{ label, route: page.route }] : [];
  });
  const groups: NavGroup[] = [{ heading: "Docs", links: guides }];
  let current: NavGroup = { heading: "Asset types", links: [] };
  groups.push(current);
  for (const line of assetIndex.split("\n")) {
    const heading = /^##\s+(.+?)\s*$/.exec(line);
    if (heading) {
      current = { heading: heading[1], links: [] };
      groups.push(current);
      continue;
    }
    const entry = /^[-*]\s+\[([^\]]+)\]\(([^)\s]+)\)/.exec(line);
    if (entry) {
      current.links.push({ label: entry[1], route: resolveLink(entry[2], ASSET_INDEX, pages) });
    }
  }
  return groups.filter((group) => group.links.length > 0);
}

/** The sidebar as HTML, marking the link to `current` as the page shown. */
export function renderNav(groups: readonly NavGroup[], current: string): string {
  return groups
    .map((group) => {
      const items = group.links
        .map((link) => {
          const here = link.route === current ? ' aria-current="page"' : "";
          return `<li><a href="${escapeHtml(link.route)}"${here}>${escapeHtml(link.label)}</a></li>`;
        })
        .join("");
      return `<section><h2>${escapeHtml(group.heading)}</h2><ul>${items}</ul></section>`;
    })
    .join("");
}

/** `text` safe to place in HTML text or a quoted attribute. */
export function escapeHtml(text: string): string {
  return text
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}
