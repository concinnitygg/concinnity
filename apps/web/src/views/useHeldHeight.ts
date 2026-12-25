// How tall a bar held at an edge of the page is, which grows with what it
// holds: kept as the CSS variable `name` on what the bar is in, so what the
// page scrolls to, such as a choice the keyboard goes to, stops short of it.

import { useCallback, type RefCallback } from "react";

// Returns what the bar is told to be. The bar may come and go.
export function useHeldHeight(name: string): RefCallback<HTMLElement> {
  return useCallback(
    (bar) => {
      const within = bar?.parentElement;
      if (!bar || !within) return;
      const watch = new ResizeObserver(([{ borderBoxSize }]) => {
        within.style.setProperty(name, `${borderBoxSize[0].blockSize}px`);
      });
      watch.observe(bar);
      return () => {
        watch.disconnect();
        within.style.removeProperty(name);
      };
    },
    [name],
  );
}
