// The key that opens the search from anywhere on the page, and closes it: Cmd+K
// on a Mac and Ctrl+K elsewhere.

import { useEffect } from "react";
import { isSearchKey } from "../state/search";

// `open` says the search is open. While another dialog is, the key does
// nothing, as what the search leads to would take the page from under it.
export function useSearchKey(onKey: () => void, open: boolean): void {
  useEffect(() => {
    const pressed = (e: KeyboardEvent) => {
      if (!isSearchKey(e, isMac())) return;
      if (!open && document.querySelector("dialog[open]")) return;
      e.preventDefault();
      onKey();
    };
    document.addEventListener("keydown", pressed);
    return () => document.removeEventListener("keydown", pressed);
  }, [onKey, open]);
}

export function isMac(): boolean {
  return /Mac|iPhone|iPad/.test(navigator.platform);
}
