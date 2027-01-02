// The page's themes: every color it is drawn in, as one object each. The style
// sheets read a color as the CSS variable of its name, so `textDim` is
// `--text-dim`. To try another look, change one of these, or write another and
// name it in `THEMES`.

export type Appearance = "light" | "dark";

export interface ThemeColors {
  // The page, and what lies on it, from the lowest up.
  bg: string;
  surface: string;
  surfaceRaised: string;
  surfaceHover: string;
  border: string;
  borderStrong: string;
  borderHover: string;
  text: string;
  textDim: string;
  textFaint: string;
  // What a button is filled with, over any of the surfaces.
  fill: string;
  fillHover: string;
  accent: string;
  accentBright: string;
  // Text on the accent.
  accentInk: string;
  accentSoft: string;
  accentGlow: string;
  busy: string;
  warn: string;
  error: string;
  errorSoft: string;
  shadow: string;
  backdrop: string;
  // The light that runs along the prompt bar.
  glint: string;
  // The glass the prompt bar is made of, as dark as a panel, and its outline
  // until it is typed in.
  barGlass: string;
  barBorder: string;
  // The glass the strips by the prompt bar are made of.
  glass: string;
  glassSolid: string;
  glassBorder: string;
  // The line between the sidebar and the page.
  sideBorder: string;
  // What a prompt's message, and an application open in the sidebar, lie on.
  panel: string;
  // What a row of the sidebar is filled with, on the sidebar or on a panel.
  sideHover: string;
  sideCurrent: string;
  // The tinted glass the machine's button and panel are made of, the light
  // behind it, and the faint one its edge catches.
  tintGlass: string;
  tintSolid: string;
  tintGlow: string;
  tintEdge: string;
  // The kinds of storage in the settings.
  storageBuild: string;
  storageSaves: string;
  storageUndo: string;
  storageVersions: string;
  storageDownloads: string;
  // The oklch lightness and chroma of the icons of what an application can start
  // from, which each have their own hue.
  kindTone: string;
}

export interface Theme {
  // Whether the browser draws its own parts, such as scrollbars, light or dark.
  appearance: Appearance;
  colors: ThemeColors;
}

const DARK: Theme = {
  appearance: "dark",
  colors: {
    bg: "#000000",
    surface: "#151617",
    surfaceRaised: "#1b1c1d",
    surfaceHover: "#262728",
    border: "rgba(255, 255, 255, 0.06)",
    borderStrong: "rgba(255, 255, 255, 0.1)",
    borderHover: "rgba(255, 255, 255, 0.2)",
    text: "#ecefed",
    textDim: "#a3a8a5",
    textFaint: "#8b918e",
    fill: "rgba(255, 255, 255, 0.07)",
    fillHover: "rgba(255, 255, 255, 0.12)",
    accent: "#40d472",
    accentBright: "#6be892",
    accentInk: "#03130a",
    accentSoft: "rgba(64, 212, 114, 0.12)",
    accentGlow: "rgba(64, 212, 114, 0.38)",
    busy: "#ffd92e",
    warn: "#e6b955",
    error: "#f2817f",
    errorSoft: "rgba(242, 129, 127, 0.1)",
    shadow: "rgba(0, 0, 0, 0.7)",
    backdrop: "rgba(0, 0, 0, 0.6)",
    glint: "#ffffff",
    barGlass: "rgba(11, 15, 12, 0.88)",
    barBorder: "rgba(255, 255, 255, 0.06)",
    glass: "rgba(29, 30, 31, 0.82)",
    glassSolid: "#1f2021",
    glassBorder: "rgba(255, 255, 255, 0.07)",
    sideBorder: "#171c19",
    panel: "#0a0d0b",
    sideHover: "rgba(200, 230, 212, 0.045)",
    sideCurrent: "rgba(200, 230, 212, 0.075)",
    tintGlass: "rgba(11, 25, 17, 0.88)",
    tintSolid: "#0e1f16",
    tintGlow: "radial-gradient(120% 80% at 100% 0%, rgba(46, 150, 90, 0.3), transparent 75%)",
    tintEdge: "rgba(200, 255, 225, 0.045)",
    storageBuild: "#338ced",
    storageSaves: "#e76624",
    storageUndo: "#00a888",
    storageVersions: "#d28e05",
    storageDownloads: "#e24d8b",
    kindTone: "0.82 0.12",
  },
};

const LIGHT: Theme = {
  appearance: "light",
  colors: {
    bg: "#f5f7f5",
    surface: "#ffffff",
    surfaceRaised: "#ffffff",
    surfaceHover: "#e8ebe9",
    border: "rgba(10, 30, 18, 0.07)",
    borderStrong: "rgba(10, 30, 18, 0.13)",
    borderHover: "rgba(10, 30, 18, 0.28)",
    text: "#141a16",
    textDim: "#4e5852",
    textFaint: "#69736d",
    fill: "rgba(10, 30, 18, 0.06)",
    fillHover: "rgba(10, 30, 18, 0.1)",
    accent: "#17803d",
    accentBright: "#146c34",
    accentInk: "#ffffff",
    accentSoft: "rgba(23, 128, 61, 0.1)",
    accentGlow: "rgba(23, 128, 61, 0.3)",
    busy: "#b38600",
    warn: "#8a5a00",
    error: "#b3261e",
    errorSoft: "rgba(179, 38, 30, 0.07)",
    shadow: "rgba(10, 30, 18, 0.22)",
    backdrop: "rgba(10, 30, 18, 0.35)",
    glint: "#17803d",
    barGlass: "rgba(255, 255, 255, 0.9)",
    barBorder: "rgba(10, 30, 18, 0.13)",
    glass: "rgba(255, 255, 255, 0.9)",
    glassSolid: "#ffffff",
    glassBorder: "rgba(10, 30, 18, 0.1)",
    sideBorder: "#c6dccf",
    panel: "#ffffff",
    sideHover: "rgba(10, 30, 18, 0.06)",
    sideCurrent: "rgba(10, 30, 18, 0.06)",
    tintGlass: "rgba(232, 244, 237, 0.96)",
    tintSolid: "#e8f4ed",
    tintGlow: "radial-gradient(120% 80% at 100% 0%, rgba(23, 128, 61, 0.14), transparent 75%)",
    tintEdge: "rgba(10, 90, 45, 0.06)",
    storageBuild: "#257de0",
    storageSaves: "#f47230",
    storageUndo: "#00b894",
    storageVersions: "#f2a600",
    storageDownloads: "#ee7fac",
    kindTone: "0.52 0.14",
  },
};

// The theme the page is drawn in for each appearance.
export const THEMES: Record<Appearance, Theme> = { light: LIGHT, dark: DARK };
