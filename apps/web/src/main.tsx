import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { startToken } from "./api/token";
import { keptTheme, showTheme } from "./state/theme";

// The page opens in the theme it last had, until it follows the settings.
showTheme(keptTheme());

const root = document.getElementById("root");
if (root) {
  // The page draws whether or not a token was read; without one it says how
  // to get one.
  void startToken().finally(() =>
    createRoot(root).render(
      <StrictMode>
        <App />
      </StrictMode>,
    ),
  );
}
