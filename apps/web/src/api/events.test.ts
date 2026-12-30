import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { follow, type Link } from "./events";

class FakeSocket {
  static opened: FakeSocket[] = [];
  onopen = () => {};
  onclose = () => {};
  onmessage: unknown = null;
  close = vi.fn();
  constructor(
    readonly url: string,
    readonly protocols: string[],
  ) {
    FakeSocket.opened.push(this);
  }
}

vi.mock("./token", () => ({ pageToken: () => "abc" }));

describe("follow", () => {
  let links: [Link, boolean][];
  const answers = (status: number) =>
    vi.stubGlobal("fetch", async () => new Response(JSON.stringify({ result: 0 }), { status }));
  const start = () => follow(() => {}, (link, fresh) => links.push([link, fresh]));

  beforeEach(() => {
    vi.useFakeTimers();
    vi.stubGlobal("WebSocket", FakeSocket);
    vi.stubGlobal("window", { location: { host: "127.0.0.1:1" } });
    FakeSocket.opened = [];
    links = [];
  });
  afterEach(() => {
    vi.useRealTimers();
    vi.unstubAllGlobals();
  });

  it("offers the token and starts afresh on each connection", async () => {
    answers(200);
    const stop = start();
    const [first] = FakeSocket.opened;
    expect([first.url, first.protocols]).toEqual(["ws://127.0.0.1:1/events", ["concinnity", "bearer.abc"]]);
    first.onopen();
    first.onclose();
    await vi.advanceTimersByTimeAsync(500);
    FakeSocket.opened[1].onopen();
    expect(links).toEqual([
      ["connecting", false],
      ["live", true],
      ["lost", false],
      ["connecting", false],
      ["live", true],
    ]);
    stop();
    expect(FakeSocket.opened[1].close).toHaveBeenCalled();
    FakeSocket.opened[1].onclose();
    await vi.advanceTimersByTimeAsync(10_000);
    expect(FakeSocket.opened).toHaveLength(2);
  });

  it("gives up only when the server refuses the token", async () => {
    answers(503);
    start();
    FakeSocket.opened[0].onclose();
    await vi.advanceTimersByTimeAsync(500);
    expect(FakeSocket.opened).toHaveLength(2);
    answers(401);
    FakeSocket.opened[1].onclose();
    await vi.advanceTimersByTimeAsync(10_000);
    expect(FakeSocket.opened).toHaveLength(2);
    expect(links.at(-1)).toEqual(["unauthorized", false]);
  });
});
