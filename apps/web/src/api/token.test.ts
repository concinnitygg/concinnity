import { describe, expect, it } from "vitest";
import { takeToken, type Swap } from "./token";

function memory() {
  const items = new Map<string, string>();
  return {
    getItem: (key: string) => items.get(key) ?? null,
    setItem: (key: string, value: string) => void items.set(key, value),
  };
}

const never: Swap = () => Promise.reject(new Error("no code to swap"));

describe("takeToken", () => {
  it("keeps the fragment's token and clears it from the address", async () => {
    const storage = memory();
    const cleared: string[] = [];
    const place = { hash: "#t=ab12", pathname: "/docs/cli", search: "?x=1" };
    expect(await takeToken(place, storage, (a) => cleared.push(a), never)).toEqual({
      token: "ab12",
      refused: false,
    });
    expect(cleared).toEqual(["/docs/cli?x=1"]);
    const reload = { hash: "", pathname: "/", search: "" };
    expect((await takeToken(reload, storage, () => {}, never)).token).toBe("ab12");
  });

  it("swaps the fragment's code for the token", async () => {
    const storage = memory();
    const cleared: string[] = [];
    const swap: Swap = (code) => Promise.resolve(code === "c0de" ? "ab12" : null);
    const place = { hash: "#c=c0de", pathname: "/", search: "" };
    expect(await takeToken(place, storage, (a) => cleared.push(a), swap)).toEqual({
      token: "ab12",
      refused: false,
    });
    expect(cleared).toEqual(["/"]);
    expect(storage.getItem("concinnity-token")).toBe("ab12");
  });

  it("says when the code is refused and keeps no token", async () => {
    const storage = memory();
    storage.setItem("concinnity-token", "old");
    const place = { hash: "#c=spent", pathname: "/", search: "" };
    const taken = await takeToken(place, storage, () => {}, () => Promise.resolve(null));
    expect(taken).toEqual({ token: null, refused: true });
  });

  it("keeps the token without storage that works", async () => {
    const broken = {
      getItem: (): string | null => {
        throw new Error("no storage");
      },
      setItem: () => {
        throw new Error("no storage");
      },
    };
    const place = { hash: "#t=ab12", pathname: "/", search: "" };
    expect((await takeToken(place, broken, () => {}, never)).token).toBe("ab12");
    const reload = { hash: "", pathname: "/", search: "" };
    expect((await takeToken(reload, broken, () => {}, never)).token).toBeNull();
  });

  it("is null when there is none and leaves another fragment alone", async () => {
    const cleared: string[] = [];
    const place = { hash: "#sessions", pathname: "/docs/api", search: "" };
    expect(await takeToken(place, memory(), (a) => cleared.push(a), never)).toEqual({
      token: null,
      refused: false,
    });
    expect(cleared).toEqual([]);
  });
});
