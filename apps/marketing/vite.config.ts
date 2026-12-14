import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import type { Plugin } from "vite";
import { defineConfig } from "vitest/config";

const SCRIPTS = resolve(import.meta.dirname, "../../scripts");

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
  plugins: [installScripts()],
  build: {
    rollupOptions: {
      input: ["index.html", "download/index.html", "404.html"],
    },
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
