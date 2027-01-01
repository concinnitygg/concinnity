// Shows the page in the theme the tool's settings choose.

import { useEffect } from "react";
import { useFeed } from "../state/context";
import { asTheme, keepTheme, keptTheme, showTheme } from "../state/theme";

export function useTheme(): void {
  const { state } = useFeed();
  const theme = state.settings ? asTheme(state.settings.theme) : null;
  useEffect(() => {
    if (theme) keepTheme(theme);
    return showTheme(theme ?? keptTheme());
  }, [theme]);
}
