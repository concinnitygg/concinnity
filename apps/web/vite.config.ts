import babel from "@rolldown/plugin-babel";
import react, { reactCompilerPreset } from "@vitejs/plugin-react";
import { defineConfig } from "vitest/config";

// `cn serve --dev` on its default port, which answers this dev server's
// page. The proxy names the server as the host, as the server requires.
const SERVER = "http://127.0.0.1:8777";
const proxied = { target: SERVER, changeOrigin: true };

export default defineConfig({
  plugins: [react(), babel({ presets: [reactCompilerPreset()] })],
  server: {
    port: 5173,
    strictPort: true,
    proxy: {
      "/api": proxied,
      "/claim": proxied,
      "/events": { ...proxied, ws: true },
      "/mcp": proxied,
    },
  },
  // The API crate embeds the build and ships it in its package.
  build: {
    outDir: "../../crates/concinnity-api/ui/dist",
    emptyOutDir: true,
  },
  test: {
    environment: "node",
    include: ["src/**/*.test.ts"],
  },
});
