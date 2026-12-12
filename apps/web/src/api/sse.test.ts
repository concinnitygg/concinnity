import { describe, expect, it } from "vitest";
import { SseParser } from "./sse";

describe("SseParser", () => {
  it("ends an event at a blank line, however the chunks split it", () => {
    const parser = new SseParser();
    expect(parser.push('data: {"kind":')).toEqual([]);
    expect(parser.push('"log"}\n')).toEqual([]);
    expect(parser.push("\ndata: 2\r\n\r\ndata: 3")).toEqual(['{"kind":"log"}', "2"]);
    expect(parser.push("\n\n")).toEqual(["3"]);
  });

  it("joins data lines and skips comments", () => {
    const parser = new SseParser();
    expect(parser.push(": still here\n\ndata:a\ndata: b\n\n")).toEqual(["a\nb"]);
  });
});
