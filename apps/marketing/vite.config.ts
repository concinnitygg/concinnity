import { readFileSync } from "node:fs";
import { extname, resolve } from "node:path";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";
import { DOCS_DIR } from "./site/docs/pages.ts";
import { docsSite } from "./site/docs/plugin.ts";
import { partials } from "./site/partials.ts";

const REPO = resolve(import.meta.dirname, "../..");
const DOCS = resolve(REPO, DOCS_DIR);
const DOCS_TEMPLATE = "docs-page.html";

// The repository's files the site publishes at its root, by name there. The
// install scripts' usage lines and the docs give those addresses.
const ROOT_FILES = {
  "favicon.svg": "assets/logo-small.svg",
  "install.sh": "scripts/install.sh",
  "install.ps1": "scripts/install.ps1",
};

function rootFiles(): Plugin {
  return {
    name: "root-files",
    generateBundle() {
      for (const [fileName, source] of Object.entries(ROOT_FILES)) {
        this.emitFile({ type: "asset", fileName, source: readFileSync(resolve(REPO, source)) });
      }
    },
    configureServer(server) {
      for (const [fileName, source] of Object.entries(ROOT_FILES)) {
        server.middlewares.use(`/${fileName}`, (_req, res) => {
          const type = extname(fileName) === ".svg" ? "image/svg+xml" : "text/plain; charset=utf-8";
          res.setHeader("Content-Type", type);
          res.end(readFileSync(resolve(REPO, source)));
        });
      }
    },
  };
}

export default defineConfig({
  plugins: [partials(), rootFiles(), docsSite({ root: DOCS, template: DOCS_TEMPLATE })],
  build: {
    rollupOptions: {
      input: ["index.html", "download/index.html", "privacy-policy.html", "security.html", "404.html", DOCS_TEMPLATE],
    },
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts", "site/**/*.test.ts"],
  },
});
