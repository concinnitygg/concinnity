// Publishes the repository's user docs folder under /docs: each page as HTML built
// into the docs page template, beside its markdown.

import { copyFileSync, mkdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import type { Plugin } from "vite";
import { DOCS_ROUTE, requestFor, SCHEMA_ROUTE, SETTINGS_SCHEMA } from "./pages.ts";
import { folderSources, loadSite, markdownOf, renderPage } from "./site.ts";

export interface DocsOptions {
  /** The user docs folder. */
  root: string;
  /** The page template, a build input relative to the Vite root. */
  template: string;
}

export function docsSite({ root, template }: DocsOptions): Plugin {
  let viteRoot = "";
  return {
    name: "docs-site",
    configResolved(config) {
      viteRoot = config.root;
    },
    // Builds every page from the template as Vite built it, then drops the
    // template itself.
    writeBundle(output) {
      const outDir = output.dir ?? join(viteRoot, "dist");
      const built = join(outDir, template);
      const shell = readFileSync(built, "utf8");
      const site = loadSite(folderSources(root));
      for (const page of site.pages) {
        write(join(outDir, page.htmlFile), renderPage(site, page, shell));
        write(join(outDir, page.markdownRoute), markdownOf(site, page));
      }
      copyFileSync(join(root, SETTINGS_SCHEMA), join(outDir, SCHEMA_ROUTE));
      rmSync(built);
    },
    configureServer(server) {
      server.watcher.add(root);
      server.watcher.on("change", (file) => {
        if (file.startsWith(root)) server.ws.send({ type: "full-reload" });
      });
      server.middlewares.use((req, res, next) => {
        const path = requestPath(req.url);
        if (!path?.startsWith(DOCS_ROUTE)) {
          next();
          return;
        }
        if (path === SCHEMA_ROUTE) {
          res.setHeader("Content-Type", "application/json; charset=utf-8");
          res.end(readFileSync(join(root, SETTINGS_SCHEMA)));
          return;
        }
        const site = loadSite(folderSources(root));
        const request = requestFor(site.pages, path);
        if (!request) {
          next();
          return;
        }
        if (request.markdown) {
          res.setHeader("Content-Type", "text/markdown; charset=utf-8");
          res.end(markdownOf(site, request.page));
          return;
        }
        const shell = readFileSync(join(viteRoot, template), "utf8");
        server
          .transformIndexHtml(path, shell)
          .then((html) => {
            res.setHeader("Content-Type", "text/html; charset=utf-8");
            res.end(renderPage(site, request.page, html));
          })
          .catch(next);
      });
    },
  };
}

// The decoded path `url` asks for, or nothing when it is malformed.
function requestPath(url: string | undefined): string | undefined {
  try {
    return decodeURIComponent(new URL(url ?? "/", "http://localhost").pathname);
  } catch {
    return undefined;
  }
}

function write(file: string, contents: string): void {
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, contents);
}
