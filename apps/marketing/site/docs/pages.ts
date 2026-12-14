// Which files under the repository's docs/ folder the site publishes, and the
// addresses each is served at.

export const DOCS_ROUTE = "/docs";

export interface Page {
  /** The source under docs/, `/`-separated, such as `assets/Bloom.md`. */
  source: string;
  /** The rendered page's address, such as `/docs/assets/Bloom`. */
  route: string;
  /** The source markdown's address, such as `/docs/assets/Bloom.md`. */
  markdownRoute: string;
  /** Where the build writes the rendered page, relative to its output folder. */
  htmlFile: string;
}

const TOP_LEVEL = ["index.md", "install.md", "cli.md", "api.md"];
const ASSETS_DIR = "assets/";

/** The index of every asset type, which the sidebar lists. */
export const ASSET_INDEX = `${ASSETS_DIR}index.md`;

/** Whether the site publishes the docs/ file at `source`. */
export function isPublished(source: string): boolean {
  if (TOP_LEVEL.includes(source)) return true;
  const rest = source.startsWith(ASSETS_DIR) ? source.slice(ASSETS_DIR.length) : null;
  return rest !== null && rest.endsWith(".md") && !rest.includes("/");
}

/** The addresses of the page built from `source`. */
export function pageFor(source: string): Page {
  const stem = source.replace(/\.md$/, "");
  const folder = stem === "index" ? "" : stem.endsWith("/index") ? stem.slice(0, -"index".length) : null;
  return {
    source,
    route: `${DOCS_ROUTE}/${folder ?? stem}`,
    markdownRoute: `${DOCS_ROUTE}/${source}`,
    htmlFile: folder === null ? `docs/${stem}.html` : `docs/${folder}index.html`,
  };
}

/** What a request for `path` asks for: a page, or a page's markdown. */
export interface Request {
  page: Page;
  markdown: boolean;
}

/** The request `path` makes of `pages`, if it names one. */
export function requestFor(pages: readonly Page[], path: string): Request | undefined {
  for (const page of pages) {
    if (path === page.markdownRoute) return { page, markdown: true };
    if (path === page.route || `${path}/` === page.route) return { page, markdown: false };
  }
  return undefined;
}
