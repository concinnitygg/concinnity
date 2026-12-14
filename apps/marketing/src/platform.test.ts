import { expect, test } from "vitest";

import { osFromUserAgent } from "./platform";

test("windows browsers get the powershell command", () => {
  const edge =
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/141.0.0.0 Safari/537.36 Edg/141.0.0.0";
  expect(osFromUserAgent(edge)).toBe("windows");
});

test("macos and linux browsers get the shell command", () => {
  const safari =
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/605.1.15 (KHTML, like Gecko) Version/26.0 Safari/605.1.15";
  const firefox = "Mozilla/5.0 (X11; Linux x86_64; rv:144.0) Gecko/20100101 Firefox/144.0";
  expect(osFromUserAgent(safari)).toBe("unix");
  expect(osFromUserAgent(firefox)).toBe("unix");
});

test("darwin is not mistaken for windows", () => {
  expect(osFromUserAgent("curl/8.7.1 (x86_64-apple-darwin24.0)")).toBe("unix");
});

test("an empty user agent falls back to the shell command", () => {
  expect(osFromUserAgent("")).toBe("unix");
});
