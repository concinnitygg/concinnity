// What closes a menu while it is `shown`: a press outside its button and itself,
// the browser's Back or Forward, or Escape, which hands the cursor back to the
// button. The refs it returns go on the two.

import { useEffect, useRef } from "react";
import { useBack } from "./useBack";

// What else closes it: the cursor going elsewhere, a resize of the window, or
// anything that scrolls.
interface Also {
  onLeave?: boolean;
  onResize?: boolean;
  onScroll?: boolean;
}

export function useMenu(shown: boolean, close: () => void, { onLeave, onResize, onScroll }: Also = {}) {
  const button = useRef<HTMLButtonElement>(null);
  const menu = useRef<HTMLDivElement>(null);
  useBack(shown, close);
  useEffect(() => {
    if (!shown) return;
    const away = (e: Event) => {
      const target = e.target as Node;
      if (!button.current?.contains(target) && !menu.current?.contains(target)) close();
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      close();
      button.current?.focus();
    };
    const listening = new AbortController();
    const { signal } = listening;
    document.addEventListener("pointerdown", away, { signal });
    document.addEventListener("keydown", escape, { signal });
    if (onLeave) document.addEventListener("focusin", away, { signal });
    if (onResize) window.addEventListener("resize", close, { signal });
    if (onScroll) window.addEventListener("scroll", close, { capture: true, signal });
    return () => listening.abort();
  }, [shown, close, onLeave, onResize, onScroll]);
  return { button, menu };
}
