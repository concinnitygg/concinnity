import logo from "../../../assets/logo-small.svg";
import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { startToken } from "./api/token";
import { keptTheme, showTheme } from "./state/theme";

// The page opens in the theme it last had, until it follows the settings.
showTheme(keptTheme());

// The tab's icon. Vite's dev server leaves a path out of the app's folder in
// index.html as it is, so the page sets it.
document.querySelector<HTMLLinkElement>('link[rel="icon"]')?.setAttribute("href", logo);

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
