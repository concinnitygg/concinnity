import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";
import { DOCS_DIR } from "./site/docs/pages.ts";
import { docsSite } from "./site/docs/plugin.ts";

const SCRIPTS = resolve(import.meta.dirname, "../../scripts");
const DOCS = resolve(import.meta.dirname, "../..", DOCS_DIR);
const DOCS_TEMPLATE = "docs-page.html";

// Publishes the install scripts at the site root, the address their usage
// lines and the docs give.
function installScripts(): Plugin {
  return {
    name: "install-scripts",
    apply: "build",
    generateBundle() {
      for (const fileName of ["install.sh", "install.ps1"]) {
        this.emitFile({
          type: "asset",
          fileName,
          source: readFileSync(resolve(SCRIPTS, fileName)),
        });
      }
    },
  };
}

export default defineConfig({
  plugins: [installScripts(), docsSite({ root: DOCS, template: DOCS_TEMPLATE })],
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
