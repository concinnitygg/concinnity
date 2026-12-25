// How far down each entry of the tab's history was, given back as the person
// returns to it, also after a reload. A page that is still being read is not as
// tall as it was, so it is held to its place as it grows, until all of it is read,
// the person moves it themselves or a moment has gone by. A page gone to anew
// starts at its top.

import { useEffect, useLayoutEffect, useRef, type RefObject } from "react";
import { useRouter } from "../router";
import { keepInTab, readTab } from "../state/tab";

const KEPT = "concinnity.scroll";

// How long a page is held while it grows.
const HELD_MS = 3000;

// The events of a person moving the page.
const MOVES = ["wheel", "pointerdown", "keydown"];

// `view` is what scrolls. While `covered`, as by the settings, it stays as it is.
// `read` says what the page shows has been read.
export function useScroll(view: RefObject<HTMLElement | null>, covered: boolean, read: boolean) {
  const { id } = useRouter().entry;
  // By the entry's id.
  const tops = useRef<Record<string, number> | null>(null);

  useLayoutEffect(() => {
    const box = view.current;
    if (!box || covered) return;
    const kept = (tops.current ??= (readTab(KEPT) ?? {}) as Record<string, number>);
    const wanted = kept[id] ?? 0;
    let holding = true;
    const settle = () => {
      holding = false;
      grown.disconnect();
    };
    const hold = () => {
      box.scrollTo(0, wanted);
      // A browser may round it.
      if (wanted === 0 || (read && box.scrollTop > wanted - 1)) settle();
    };
    const grown = new MutationObserver(hold);
    grown.observe(box, { childList: true, subtree: true });
    hold();
    const moved = () => {
      if (!holding) kept[id] = box.scrollTop;
    };
    const held = window.setTimeout(settle, HELD_MS);
    MOVES.forEach((move) => window.addEventListener(move, settle, { capture: true, passive: true }));
    box.addEventListener("scroll", moved, { passive: true });
    return () => {
      settle();
      window.clearTimeout(held);
      MOVES.forEach((move) => window.removeEventListener(move, settle, { capture: true }));
      box.removeEventListener("scroll", moved);
    };
  }, [view, covered, id, read]);

  useEffect(() => {
    const leave = () => tops.current && keepInTab(KEPT, tops.current);
    window.addEventListener("pagehide", leave);
    return () => window.removeEventListener("pagehide", leave);
  }, []);
}
