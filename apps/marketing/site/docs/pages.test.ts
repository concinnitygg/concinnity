import { describe, expect, it } from "vitest";
import { isPublished, pageFor, requestFor } from "./pages.ts";

describe("isPublished", () => {
  it("takes the top-level pages and the asset pages", () => {
    for (const source of ["index.md", "install.md", "cli.md", "api.md", "assets/Bloom.md", "assets/index.md"]) {
      expect(isPublished(source), source).toBe(true);
    }
  });

  it("leaves out everything else", () => {
    for (const source of ["spec.md", "tutorials/index.md", "assets/deep/Bloom.md", "assets/logo.png"]) {
      expect(isPublished(source), source).toBe(false);
    }
  });
});

describe("pageFor", () => {
  it("serves a page without its extension", () => {
    expect(pageFor("assets/Bloom.md")).toEqual({
      source: "assets/Bloom.md",
      route: "/docs/assets/Bloom",
      markdownRoute: "/docs/assets/Bloom.md",
      htmlFile: "docs/assets/Bloom.html",
    });
  });

  it("serves an index at its folder", () => {
    expect(pageFor("index.md")).toMatchObject({ route: "/docs/", htmlFile: "docs/index.html" });
    expect(pageFor("assets/index.md")).toMatchObject({
      route: "/docs/assets/",
      markdownRoute: "/docs/assets/index.md",
      htmlFile: "docs/assets/index.html",
    });
  });
});

describe("requestFor", () => {
  const pages = ["index.md", "assets/index.md", "assets/Bloom.md"].map(pageFor);

  it("finds a page or its markdown", () => {
    expect(requestFor(pages, "/docs/assets/Bloom")).toEqual({ page: pages[2], markdown: false });
    expect(requestFor(pages, "/docs/assets/Bloom.md")).toEqual({ page: pages[2], markdown: true });
  });

  it("finds a folder's index with or without its slash", () => {
    expect(requestFor(pages, "/docs")?.page).toBe(pages[0]);
    expect(requestFor(pages, "/docs/assets")?.page).toBe(pages[1]);
    expect(requestFor(pages, "/docs/assets/")?.page).toBe(pages[1]);
  });

  it("names nothing else", () => {
    expect(requestFor(pages, "/docs/assets/Gone")).toBeUndefined();
    expect(requestFor(pages, "/download/")).toBeUndefined();
  });
});
