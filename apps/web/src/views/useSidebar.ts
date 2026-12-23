// Whether the sidebar shows, and how: kept open beside the page, out over it
// while the mouse is on it or on its button, or, on a narrow screen, out as a
// drawer. Its button keeps it open or hides it. Hidden or not with an
// application open is remembered; with none it has little to show, so it starts
// hidden.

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
  // Put it away if it is over the page.
  leave: () => void;
  // The mouse coming to and leaving the sidebar and its button.
  onEnter: (e: PointerEvent) => void;
  onLeave: () => void;
  // Whether the cursor is in its search, which keeps it out.
  onTyping: (typing: boolean) => void;
}

// `id` and `button` are the sidebar's element and its button's, `inApp` says an
// application's page is open, and `covered` that a dialog is over the page.
export function useSidebar(id: string, button: string, inApp: boolean, covered: boolean): SidebarView {
  const { shown: drawer, narrow, toggle: toggleDrawer, close } = useDrawer(id, button, covered);
  const [beside, setBeside] = useState(keptOpen);
  const [besideHome, setBesideHome] = useState(false);
  const [hovered, setHovered] = useState(false);
  const [typing, setTyping] = useState(false);
  const docked = !narrow && (inApp ? beside : besideHome);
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
    if (inApp) {
      setBeside(!docked);
      keep(!docked);
    } else {
      setBesideHome(!docked);
    }
  };

  return {
    docked,
    over: drawer || peeking,
    drawer,
    toggle,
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
