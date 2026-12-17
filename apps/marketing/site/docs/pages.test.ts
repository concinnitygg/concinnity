import { describe, expect, it } from "vitest";
import { isPublished, pageFor, requestFor } from "./pages.ts";

describe("isPublished", () => {
  it("takes every markdown page, at any depth", () => {
    for (const source of ["index.md", "cli.md", "assets/Bloom.md", "tutorials/index.md", "tutorials/deep/pong.md"]) {
      expect(isPublished(source), source).toBe(true);
    }
  });

  it("leaves out every other file", () => {
    for (const source of ["assets/logo.png", "notes.txt"]) {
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
