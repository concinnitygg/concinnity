// Minimal client-side router. It tracks `location.pathname` and intercepts
// same-origin link clicks anywhere in the page, since links inside rendered
// markdown are plain <a> tags. An in-app path navigates without a page load;
// new-tab links, downloads, other origins and modified clicks are left to the
// browser.

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";

interface Router {
  path: string;
  navigate: (to: string) => void;
}

const RouterContext = createContext<Router>({
  path: "/",
  navigate: () => {},
});

// Beside its provider, since this hook is the router's whole surface.
// eslint-disable-next-line react-refresh/only-export-components
export function useRouter(): Router {
  return useContext(RouterContext);
}

export function RouterProvider({ children }: { children: ReactNode }) {
  const [path, setPath] = useState(() => window.location.pathname);

  const navigate = useCallback((to: string) => {
    const here = window.location.pathname + window.location.search + window.location.hash;
    if (to !== here) {
      window.history.pushState(null, "", to);
    }
    const next = new URL(to, window.location.origin);
    setPath(next.pathname);
    if (!next.hash) window.scrollTo(0, 0);
  }, []);

  // Back/forward.
  useEffect(() => {
    const onPop = () => setPath(window.location.pathname);
    window.addEventListener("popstate", onPop);
    return () => window.removeEventListener("popstate", onPop);
  }, []);

  // Intercept in-app link clicks anywhere in the tree, including links rendered
  // from markdown.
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
      navigate(url.pathname + url.search + url.hash);
    };
    document.addEventListener("click", onClick);
    return () => document.removeEventListener("click", onClick);
  }, [navigate]);

  return (
    <RouterContext.Provider value={{ path, navigate }}>
      {children}
    </RouterContext.Provider>
  );
}
