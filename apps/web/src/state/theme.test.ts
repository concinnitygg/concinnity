import { describe, expect, it } from "vitest";
import { asTheme, shown, variables } from "./theme";
import { THEMES } from "./themes";

describe("theme", () => {
  it("follows the system unless one is chosen", () => {
    expect(shown("system", true)).toBe("light");
    expect(shown("system", false)).toBe("dark");
    expect(shown("light", false)).toBe("light");
    expect(shown("dark", true)).toBe("dark");
  });

  it("reads anything else as the system's", () => {
    expect(asTheme("light")).toBe("light");
    expect(asTheme(undefined)).toBe("system");
    expect(asTheme("sepia")).toBe("system");
  });

  it("names a color's variable as the style sheets do", () => {
    const set = new Map(variables(THEMES.dark));
    expect(set.get("--bg")).toBe(THEMES.dark.colors.bg);
    expect(set.get("--text-dim")).toBe(THEMES.dark.colors.textDim);
  });
});
