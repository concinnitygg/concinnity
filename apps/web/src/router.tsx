// Minimal client-side router. It tracks the tab's place in its history and
// intercepts same-origin link clicks anywhere in the page. An in-app path
// navigates without a page load; new-tab links, downloads, other origins and
// modified clicks are left to the browser.

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { entryOf, placeAfter, type Entry, type Place } from "./state/entry";

interface Router extends Place {
  navigate: (to: string) => void;
  // Go to `to` in place of where the page is, which Back then skips.
  replace: (to: string) => void;
  // Keep with the settings' entry the id of the folder opened from them.
  openUnder: (folder: string) => void;
  // Go back to where the page was.
  back: () => void;
}

const RouterContext = createContext<Router>({
  path: "/",
  entry: { id: "", under: null, opened: null },
  navigate: () => {},
  replace: () => {},
  openUnder: () => {},
  back: () => {},
});

// Beside its provider, since this hook is the router's whole surface.
// eslint-disable-next-line react-refresh/only-export-components
export function useRouter(): Router {
  return useContext(RouterContext);
}

export function RouterProvider({ children }: { children: ReactNode }) {
  const [place, setPlace] = useState(here);
  // Whether a step back was asked for and has not come yet, so a second click
  // takes no second step.
  const leaving = useRef(false);

  const navigate = useCallback((to: string) => {
    if (to === window.location.pathname) return;
    const next = placeAfter(here(), to, crypto.randomUUID());
    write(next.entry, to, next.replaces);
    setPlace(next);
  }, []);

  const replace = useCallback((to: string) => {
    const entry = { id: crypto.randomUUID(), under: null, opened: null };
    write(entry, to, true);
    setPlace({ path: to, entry });
  }, []);

  const openUnder = useCallback((folder: string) => {
    const { path, entry } = here();
    const next = { path, entry: { ...entry, opened: folder } };
    write(next.entry, path, true);
    setPlace(next);
  }, []);

  const back = useCallback(() => {
    if (leaving.current) return;
    leaving.current = true;
    window.history.back();
  }, []);

  // Back/forward.
  useEffect(() => {
    const onPop = () => {
      leaving.current = false;
      setPlace(here());
    };
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // Intercept in-app link clicks anywhere in the tree.
  useEffect(() => {
    const onClick = (e: MouseEvent) => {
      if (
        e.defaultPrevented ||
        e.button !== 0 ||
        e.metaKey ||
        e.ctrlKey ||
        e.shiftKey ||
        e.altKey
      ) {
        return;
      }
      const anchor = (e.target as HTMLElement | null)?.closest("a");
      if (!anchor) return;
      if (
        anchor.target === "_blank" ||
        anchor.hasAttribute("download") ||
        anchor.getAttribute("rel") === "external"
      ) {
        return;
      }
      const href = anchor.getAttribute("href");
      if (!href || href.startsWith("#")) return;
      const url = new URL(anchor.href, window.location.origin);
      if (url.origin !== window.location.origin) return;
      e.preventDefault();
      navigate(url.pathname);
    };
    document.addEventListener("click", onClick);
    return () => document.removeEventListener("click", onClick);
  }, [navigate]);

  return (
    <RouterContext.Provider value={{ ...place, navigate, replace, openUnder, back }}>
      {children}
    </RouterContext.Provider>
  );
}

// Where the tab is, its history entry named if the page has not named it yet.
function here(): Place {
  const path = window.location.pathname;
  const kept = entryOf(window.history.state);
  if (kept) return { path, entry: kept };
  const entry = { id: crypto.randomUUID(), under: null, opened: null };
  write(entry, path, true);
  return { path, entry };
}

function write(entry: Entry, path: string, replaces: boolean) {
  try {
    if (replaces) window.history.replaceState(entry, "", path);
    else window.history.pushState(entry, "", path);
  } catch {
    // A browser refuses many in a short time, as from an arrow key held in the
    // settings' tabs. The page goes there all the same.
  }
}
