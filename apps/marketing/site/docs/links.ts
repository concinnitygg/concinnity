// Where a link written in a docs page points on the site. Pages link each
// other by file (`Bloom.md`, `assets/AppConfig.md`, `cli.md#cn-mcp`) so they
// read as plain markdown on GitHub too.

import { posix } from "node:path";
import { DOCS_DIR, type Page } from "./pages.ts";

// Where a file the site does not publish is read instead.
export const REPOSITORY_BLOB = "https://github.com/concinnitygg/concinnity/blob/main";

/**
 * The address of `href`, written in the page built from `from`: a published
 * page's route, the file on GitHub for any other file in the repository, or
 * `href` as written when it is external or in-page.
 */
export function resolveLink(href: string, from: string, pages: ReadonlyMap<string, Page>): string {
  if (/^[a-z][a-z0-9+.-]*:/i.test(href) || href.startsWith("//") || href.startsWith("#")) {
    return href;
  }
  const hashAt = href.indexOf("#");
  const file = hashAt < 0 ? href : href.slice(0, hashAt);
  const hash = hashAt < 0 ? "" : href.slice(hashAt);
  const source = posix.normalize(posix.join(posix.dirname(from), file));
  const page = pages.get(source);
  if (page) return page.route + hash;
  return `${REPOSITORY_BLOB}/${posix.normalize(posix.join(DOCS_DIR, source))}${hash}`;
}
