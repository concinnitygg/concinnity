import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { readUntilDone } from "./retry";

beforeEach(() => void vi.useFakeTimers());
afterEach(() => void vi.useRealTimers());

describe("readUntilDone", () => {
  it("reads again after each failure, and no more once it worked", async () => {
    const read = vi.fn().mockRejectedValueOnce("down").mockRejectedValueOnce("still down").mockResolvedValue("up");
    const onRead = vi.fn();
    const onFailed = vi.fn();
    readUntilDone(read, onRead, onFailed);
    await vi.advanceTimersByTimeAsync(0);
    expect(read).toHaveBeenCalledTimes(1);
    await vi.advanceTimersByTimeAsync(60_000);
    expect(read).toHaveBeenCalledTimes(3);
    expect(onFailed.mock.calls).toEqual([["down"], ["still down"]]);
    expect(onRead.mock.calls).toEqual([["up"]]);
  });

  it("neither reads nor says anything once stopped", async () => {
    const read = vi.fn().mockRejectedValue("down");
    const onFailed = vi.fn();
    const stop = readUntilDone(read, vi.fn(), onFailed);
    await vi.advanceTimersByTimeAsync(0);
    stop();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(read).toHaveBeenCalledTimes(1);
    // Stopped while a read was on its way.
    readUntilDone(read, vi.fn(), onFailed)();
    await vi.advanceTimersByTimeAsync(60_000);
    expect(read).toHaveBeenCalledTimes(2);
    expect(onFailed).toHaveBeenCalledTimes(1);
  });
});
