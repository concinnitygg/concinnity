// Whether the sidebar shows, and how: kept open beside the page, out over it
// while the mouse is on it or on its button, or, on a narrow screen, out as a
// drawer. Its button keeps it open or hides it, which is remembered. It starts
// open, and as a drawer starts put away.

import { useCallback, useEffect, useState, type PointerEvent } from "react";
import { useDrawer } from "./useDrawer";

const KEPT = "concinnity.sidebar";
const HIDDEN = "hidden";

export interface SidebarView {
  // Kept open beside the page.
  docked: boolean;
  // Out over the page.
  over: boolean;
  // Out as a drawer, which covers the page.
  drawer: boolean;
  // The button's click.
  toggle: () => void;
  // Bring it out for what the cursor is put in, without keeping it open.
  show: () => void;
  // Put it away if it is over the page.
  leave: () => void;
  // The mouse coming to and leaving the sidebar and its button.
  onEnter: (e: PointerEvent) => void;
  onLeave: () => void;
  // Whether the cursor is in its filter, which keeps it out.
  onTyping: (typing: boolean) => void;
}

// `id` and `button` are the sidebar's element and its button's, and `covered`
// says a dialog is over the page.
export function useSidebar(id: string, button: string, covered: boolean): SidebarView {
  const { shown: drawer, narrow, toggle: toggleDrawer, close } = useDrawer(id, button, covered);
  const [beside, setBeside] = useState(keptOpen);
  const [hovered, setHovered] = useState(false);
  const [typing, setTyping] = useState(false);
  const docked = !narrow && beside;
  const peeking = !narrow && !docked && (hovered || typing);

  const unpeek = useCallback(() => {
    setHovered(false);
    setTyping(false);
  }, []);

  useEffect(() => {
    if (!peeking) return;
    const escape = (e: KeyboardEvent) => {
      if (e.key === "Escape") unpeek();
    };
    document.addEventListener("keydown", escape);
    return () => document.removeEventListener("keydown", escape);
  }, [peeking, unpeek]);

  const toggle = () => {
    if (narrow) {
      toggleDrawer();
      return;
    }
    unpeek();
    setBeside(!docked);
    keep(!docked);
  };

  return {
    docked,
    over: drawer || peeking,
    drawer,
    toggle,
    show: () => {
      if (narrow) {
        if (!drawer) toggleDrawer();
      } else if (!docked) {
        // Out while the cursor is in it, as its filter has it.
        setTyping(true);
      }
    },
    leave: () => {
      unpeek();
      if (drawer) close();
    },
    // A finger has no hover: its tap is the button's click.
    onEnter: (e) => e.pointerType === "mouse" && setHovered(true),
    onLeave: () => setHovered(false),
    onTyping: setTyping,
  };
}

function keptOpen(): boolean {
  try {
    return localStorage.getItem(KEPT) !== HIDDEN;
  } catch {
    return true;
  }
}

function keep(open: boolean) {
  try {
    if (open) localStorage.removeItem(KEPT);
    else localStorage.setItem(KEPT, HIDDEN);
  } catch {
    // Without storage it starts open.
  }
}
