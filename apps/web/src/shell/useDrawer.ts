// The sidebar as a drawer, on a screen too narrow to keep it beside the page:
// whether it is out, and the keyboard's part in it. Escape puts it away, as do
// the browser's Back and Forward. The cursor moves into it as it comes out, and
// after to its button, unless what put it away took the cursor elsewhere.

import { useCallback, useEffect, useRef, useState, useSyncExternalStore } from "react";
import { useBack } from "../shared/useBack";

// The width the stylesheet turns the sidebar into a drawer at.
const NARROW = "(max-width: 640px)";

export interface Drawer {
  // Whether it is out over the page.
  shown: boolean;
  // Whether the screen is one the sidebar is a drawer on.
  narrow: boolean;
  toggle: () => void;
  // Put it away.
  close: () => void;
}

// `id` is the drawer's element, and `button` that of the button that brings it
// out. `covered` says a dialog is over the page: one opened from the drawer
// leaves the cursor nowhere as it closes, and the button takes it.
export function useDrawer(id: string, button: string, covered: boolean): Drawer {
  const [asked, setAsked] = useState(false);
  const narrow = useSyncExternalStore(watchNarrow, isNarrow);
  const shown = asked && narrow;
  const was = useRef(false);
  const wasCovered = useRef(false);
  const close = useCallback(() => setAsked(false), []);
  useBack(shown, close);

  useEffect(() => {
    if (shown) {
      // One brought out for something in it leaves the cursor there.
      const drawer = document.getElementById(id);
      if (!drawer?.contains(document.activeElement)) {
        drawer?.querySelector<HTMLElement>("a[href], button, input")?.focus();
      }
    } else if (was.current && lost(id)) {
      document.getElementById(button)?.focus();
    }
    was.current = shown;
  }, [shown, id, button]);

  // A dialog hands the cursor back to what opened it, which is of no use when
  // that is in the drawer, now put away.
  useEffect(() => {
    if (!covered && wasCovered.current && narrow && !shown && lost(id)) document.getElementById(button)?.focus();
    wasCovered.current = covered;
  }, [covered, narrow, shown, id, button]);

  useEffect(() => {
    if (!shown) return;
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") setAsked(false);
    };
    document.addEventListener("keydown", escape);
    return () => document.removeEventListener("keydown", escape);
  }, [shown]);

  // A window made wide puts it away for good.
  if (asked && !narrow) setAsked(false);

  return { shown, narrow, toggle: () => setAsked(!shown), close };
}

// Whether the cursor is nowhere, or in the drawer `id` names.
function lost(id: string): boolean {
  const at = document.activeElement;
  return at === document.body || (document.getElementById(id)?.contains(at) ?? false);
}

function isNarrow(): boolean {
  return window.matchMedia(NARROW).matches;
}

function watchNarrow(changed: () => void): () => void {
  const query = window.matchMedia(NARROW);
  query.addEventListener("change", changed);
  return () => query.removeEventListener("change", changed);
}
