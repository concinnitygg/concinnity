// Which theme the page is in: the one the tool's settings choose, kept in the
// browser too so the page opens in it before the settings are read.

import { type Appearance, THEMES, type Theme } from "./themes";

const KEPT = "concinnity-theme";
const LIGHT = "(prefers-color-scheme: light)";

export type ThemeChoice = "system" | Appearance;

// `value` as a choice, or the system's for anything else.
export function asTheme(value: unknown): ThemeChoice {
  return value === "light" || value === "dark" ? value : "system";
}

// What `choice` looks like on a system that is light or not.
export function shown(choice: ThemeChoice, systemLight: boolean): Appearance {
  if (choice === "system") return systemLight ? "light" : "dark";
  return choice;
}

// What the style sheets read `theme` from: a CSS variable for each color, and a
// dropdown's arrow, which is a picture and so has the color of dim text in it.
export function variables({ colors }: Theme): [string, string][] {
  const arrow = `<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 12 12' fill='none' stroke='${colors.textDim}' stroke-width='1.5' stroke-linecap='round' stroke-linejoin='round'><path d='M2.5 4.5 6 8l3.5-3.5'/></svg>`;
  return [
    ...Object.entries(colors).map(([name, color]): [string, string] => [
      `--${name.replace(/[A-Z]/g, (letter) => `-${letter.toLowerCase()}`)}`,
      color,
    ]),
    ["--select-arrow", `url("data:image/svg+xml,${encodeURIComponent(arrow)}")`],
  ];
}

// Show the theme of `choice`, following the system while it is the system's,
// until the function returned is called.
export function showTheme(choice: ThemeChoice): () => void {
  const system = window.matchMedia(LIGHT);
  const show = () => {
    const theme = THEMES[shown(choice, system.matches)];
    const { style } = document.documentElement;
    style.colorScheme = theme.appearance;
    for (const [name, value] of variables(theme)) style.setProperty(name, value);
  };
  show();
  system.addEventListener("change", show);
  return () => system.removeEventListener("change", show);
}

export function keepTheme(choice: ThemeChoice): void {
  try {
    localStorage.setItem(KEPT, choice);
  } catch {
    // Without storage the page starts in the system's theme.
  }
}

export function keptTheme(): ThemeChoice {
  try {
    return asTheme(localStorage.getItem(KEPT));
  } catch {
    return "system";
  }
}
