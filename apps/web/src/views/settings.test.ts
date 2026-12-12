import { describe, expect, it } from "vitest";
import type { ToolInfo } from "../api/client";
import { choiceOf, engineControls, label, UNSET, valueOf } from "./settings";

describe("choiceOf and valueOf", () => {
  it("round-trip a setting that may be left to the default", () => {
    const flag = { type: "maybe_flag" } as const;
    for (const value of [true, false, null]) {
      expect(valueOf(flag, choiceOf(value))).toBe(value);
    }
    const api = { type: "maybe_choice", choices: ["metal", "vulkan"] } as const;
    expect(choiceOf("vulkan")).toBe("vulkan");
    expect(valueOf(api, "vulkan")).toBe("vulkan");
    expect(valueOf(api, UNSET)).toBeNull();
  });
});

describe("engineControls", () => {
  it("reads each setting tool's choices, and none for a tool not listed", () => {
    const tool = (name: string, param: string, choices: string[]): ToolInfo => ({
      name,
      description: "",
      inputSchema: { properties: { [param]: { type: "string", enum: choices } } },
    });
    const controls = engineControls([
      tool("quality-set", "setting", ["graphics_quality", "ssao"]),
      tool("view-set", "mode", ["lit", "wireframe"]),
    ]);
    expect(controls).toEqual({
      quality: ["graphics_quality", "ssao"],
      views: ["lit", "wireframe"],
      shows: [],
    });
  });
});

describe("label", () => {
  it("reads a key as words", () => {
    expect(label("graphics_quality")).toBe("Graphics quality");
    expect(label("key-jump")).toBe("Key jump");
  });
});
