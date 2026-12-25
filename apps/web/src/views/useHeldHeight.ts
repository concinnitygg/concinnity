// How tall a bar held at an edge of the page is, which grows with what it
// holds: kept as the CSS variable `name` on what the bar is in, so what the
// page scrolls to, such as a choice the keyboard goes to, stops short of it.

import { useLayoutEffect, useRef, type RefObject } from "react";

// Returns what the bar is told to be.
export function useHeldHeight(name: string): RefObject<HTMLDivElement | null> {
  const held = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const bar = held.current;
    const within = bar?.parentElement;
    if (!bar || !within) return;
    const watch = new ResizeObserver(() => {
      within.style.setProperty(name, `${bar.offsetHeight}px`);
    });
    watch.observe(bar);
    return () => {
      watch.disconnect();
      within.style.removeProperty(name);
    };
  }, [name]);
  return held;
}
