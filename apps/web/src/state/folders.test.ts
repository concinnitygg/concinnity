import { describe, expect, it } from "vitest";
import { openFolder, type Folder } from "./folders";

const folder = (id: string, started = false): Folder => ({
  id,
  path: `/work/${id}`,
  name: id,
  parent: "/work",
  started,
  removable: !started,
});

describe("openFolder", () => {
  const folders = [folder("arena"), folder("home", true), folder("pong")];

  it("opens the folder asked for while it is listed", () => {
    expect(openFolder(folders, "pong")?.id).toBe("pong");
  });

  it("opens the one the server started in when the asked one is gone", () => {
    expect(openFolder(folders, "gone")?.id).toBe("home");
    expect(openFolder(folders, null)?.id).toBe("home");
  });

  it("opens the first with none started in, and none with none listed", () => {
    expect(openFolder([folder("arena"), folder("pong")], null)?.id).toBe("arena");
    expect(openFolder([], "arena")).toBeNull();
  });
});
