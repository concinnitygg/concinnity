// Which files the site publishes from the repository's user docs folder, and
// the addresses each is served at.

/** The folder the site publishes, relative to the repository root. */
export const DOCS_DIR = "docs/user";

export const DOCS_ROUTE = "/docs";

export interface Page {
  /** The source under the docs folder, `/`-separated, such as `assets/Bloom.md`. */
  source: string;
  /** The rendered page's address, such as `/docs/assets/Bloom`. */
  route: string;
  /** The source markdown's address, such as `/docs/assets/Bloom.md`. */
  markdownRoute: string;
  /** Where the build writes the rendered page, relative to its output folder. */
  htmlFile: string;
}

/** The index of every asset type, which the sidebar lists. */
export const ASSET_INDEX = "assets/index.md";

/** Whether the site publishes the file at `source`: every markdown page. */
export function isPublished(source: string): boolean {
  return source.endsWith(".md");
}

/** The file the site publishes as it is: the schema a settings file names. */
export const SETTINGS_SCHEMA = "settings.schema.json";

/** The address `SETTINGS_SCHEMA` is served at. */
export const SCHEMA_ROUTE = `${DOCS_ROUTE}/${SETTINGS_SCHEMA}`;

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
