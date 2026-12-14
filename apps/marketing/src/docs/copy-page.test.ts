import { expect, test } from "vitest";

import { copyPage, type PageClipboard } from "./copy-page";

function clipboard() {
  const written: string[] = [];
  const board: PageClipboard = {
    async write(text) {
      written.push(await text);
    },
  };
  return { board, written };
}

test("copies the text at the address", async () => {
  const { board, written } = clipboard();
  const copied = await copyPage("/docs/cli.md", async (url) => `text of ${url}`, board);
  expect(copied).toBe(true);
  expect(written).toEqual(["text of /docs/cli.md"]);
});

test("reports a page it could not load", async () => {
  const { board, written } = clipboard();
  const copied = await copyPage("/docs/gone.md", () => Promise.reject(new Error("404")), board);
  expect(copied).toBe(false);
  expect(written).toEqual([]);
});
