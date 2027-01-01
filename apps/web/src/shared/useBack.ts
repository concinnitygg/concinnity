// Calls `close` as the browser's Back or Forward leaves the page, for what lies
// over it, such as a menu, while that is `shown`.

import { useEffect } from "react";

export function useBack(shown: boolean, close: () => void) {
  useEffect(() => {
    if (!shown) return;
    window.addEventListener("popstate", close);
    return () => window.removeEventListener("popstate", close);
  }, [shown, close]);
}
