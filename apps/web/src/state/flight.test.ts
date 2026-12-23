import { describe, expect, it } from "vitest";
import { land, launch } from "./flight";

describe("a prompt's flight", () => {
  const flight = { text: "a race", left: 10, top: 600 };

  it("lands once, at the run of the same prompt", () => {
    launch(flight, 0);
    expect(land("another", 1)).toBeNull();
    expect(land("a race", 2)).toEqual(flight);
    expect(land("a race", 3)).toBeNull();
  });

  it("is over when the prompt is refused or its run is long in coming", () => {
    launch(flight, 0);
    launch(null);
    expect(land("a race", 1)).toBeNull();
    launch(flight, 0);
    expect(land("a race", 60_000)).toBeNull();
  });
});
