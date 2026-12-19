// The page's theme: the one the tool's settings choose, kept in the browser too
// so the page opens in it before the settings are read.

const KEPT = "concinnity-theme";
const LIGHT = "(prefers-color-scheme: light)";

export type Theme = "system" | "light" | "dark";

// `value` as a theme, or the system's for anything else.
export function asTheme(value: unknown): Theme {
  return value === "light" || value === "dark" ? value : "system";
}

// What `theme` looks like on a system that is light or not.
export function shown(theme: Theme, systemLight: boolean): "light" | "dark" {
  if (theme === "system") return systemLight ? "light" : "dark";
  return theme;
}

// Show `theme`, following the system while it is the system's, until the
// function returned is called.
export function showTheme(theme: Theme): () => void {
  const system = window.matchMedia(LIGHT);
  const show = () => {
    document.documentElement.dataset.theme = shown(theme, system.matches);
  };
  show();
  system.addEventListener("change", show);
  return () => system.removeEventListener("change", show);
}

export function keepTheme(theme: Theme): void {
  try {
    localStorage.setItem(KEPT, theme);
  } catch {
    // Without storage the page starts in the system's theme.
  }
}

export function keptTheme(): Theme {
  try {
    return asTheme(localStorage.getItem(KEPT));
  } catch {
    return "system";
  }
}
