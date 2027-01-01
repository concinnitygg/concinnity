// Puts the markup the pages share, the files in site/partials, into each page
// that names it.

import { readFileSync } from "node:fs";
import { join } from "node:path";
import type { Plugin } from "vite";

const PARTIALS = join(import.meta.dirname, "partials");

/** `html` with each `<!--include:name-->` and its indent replaced by that partial. */
export function includePartials(html: string): string {
  const page = html.replace(/ *<!--include:([a-z-]+)-->/g, (_marker, name: string) =>
    readFileSync(join(PARTIALS, `${name}.html`), "utf8").trimEnd(),
  );
  // A misspelled marker, or one inside a partial, would publish as a comment.
  const left = /<!--\s*include\b[^]*?-->/i.exec(page);
  if (left) throw new Error(`cannot include ${left[0]}`);
  return page;
}

export function partials(): Plugin {
  return {
    name: "partials",
    // Before Vite reads the page, so it resolves the links in a partial too.
    transformIndexHtml: { order: "pre", handler: includePartials },
    configureServer(server) {
      server.watcher.on("change", (file) => {
        if (file.startsWith(PARTIALS)) server.ws.send({ type: "full-reload" });
      });
    },
  };
}
