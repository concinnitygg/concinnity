// Closes a menu while it is `shown` on a click outside `box`, the browser's Back
// or Forward, or Escape, which hands the cursor back to its button, the first in
// the box.

import { useEffect, type RefObject } from "react";
import { useBack } from "./useBack";

export function useDismiss(box: RefObject<HTMLElement | null>, shown: boolean, close: () => void) {
  useBack(shown, close);
  useEffect(() => {
    if (!shown) return;
    const away = (e: PointerEvent) => {
      if (!box.current?.contains(e.target as Node)) close();
    };
    const escape = (e: KeyboardEvent) => {
      if (e.key !== "Escape") return;
      close();
      box.current?.querySelector("button")?.focus();
    };
    document.addEventListener("pointerdown", away);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", away);
      document.removeEventListener("keydown", escape);
    };
  }, [box, shown, close]);
}
