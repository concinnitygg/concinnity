// What of the sidebar's list of applications is in sight: whether it is cut off
// at either end, and which rows are scrolled away. The open application's row
// is brought into sight as it is opened. A row is marked `data-app` with its
// application's file.

import { useEffect, useRef, useState, type RefObject } from "react";

// As long as rows slide (`.slide` in the stylesheet).
const SLIDE_MS = 200;
// The room left over a row brought into sight, clear of the fade, and under it,
// for the first of what it expands to.
const OVER = 24;
const UNDER = 110;

export interface Sight {
  above: boolean;
  below: boolean;
  // The files of the rows out of sight, of those watched.
  hidden: string[];
}

const ALL: Sight = { above: false, below: false, hidden: [] };

// What the person scrolls the list with.
const HANDS = ["wheel", "touchmove", "pointerdown", "keydown"];

// `files` are the rows', `watched` those told of in `hidden`, and `open` that of
// the open application, brought into sight again each time `asks` changes, and
// once its assets are `read` unless the person moved the list meanwhile.
export function useSight(
  list: RefObject<HTMLElement | null>,
  files: string[],
  watched: string[],
  open: string | null,
  read: boolean,
  asks: number,
): Sight {
  const [sight, setSight] = useState(ALL);
  const rows = JSON.stringify(files);
  const watching = JSON.stringify(watched);

  useEffect(() => {
    const el = list.current;
    if (!el) return;
    const look = () => {
      const next = sightOf(el, JSON.parse(watching) as string[]);
      setSight((had) => (JSON.stringify(had) === JSON.stringify(next) ? had : next));
    };
    // Each row too: one may grow by what another shrinks.
    const sizes = new ResizeObserver(look);
    for (const box of [el, ...el.children]) sizes.observe(box);
    el.addEventListener("scroll", look, { passive: true });
    return () => {
      sizes.disconnect();
      el.removeEventListener("scroll", look);
    };
  }, [list, rows, watching]);

  // What the list was last scrolled for, and whether the person moved it since.
  const last = useRef({ open: null as string | null, asks, moved: false });
  useEffect(() => {
    const el = list.current;
    if (!el) return;
    // A press on a row scrolls nothing; one on the scroll bar is the list's own.
    const moved = (event: Event) => {
      if (event.type !== "pointerdown" || event.target === el) last.current.moved = true;
    };
    for (const hand of HANDS) el.addEventListener(hand, moved, { passive: true });
    return () => {
      for (const hand of HANDS) el.removeEventListener(hand, moved);
    };
  }, [list, rows]);

  // Along with the rows that slide meanwhile, so it ends in sight wherever they
  // leave it.
  useEffect(() => {
    if (last.current.open !== open || last.current.asks !== asks) last.current = { open, asks, moved: false };
    const el = list.current;
    if (!el || open === null || last.current.moved) return;
    const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const end = performance.now() + (calm ? 0 : SLIDE_MS);
    let then = performance.now();
    let frame = 0;
    const step = (now: number) => {
      const left = end - then;
      el.scrollTop += offBy(el, open) * (left > 0 ? Math.min(1, (now - then) / left) : 1);
      then = now;
      if (now < end) frame = requestAnimationFrame(step);
    };
    frame = requestAnimationFrame(step);
    return () => cancelAnimationFrame(frame);
  }, [list, open, read, asks]);

  return sight;
}

function rowOf(list: HTMLElement, file: string): DOMRect | undefined {
  return list.querySelector(`[data-app="${CSS.escape(file)}"]`)?.getBoundingClientRect();
}

function sightOf(list: HTMLElement, watched: string[]): Sight {
  const { top, bottom } = list.getBoundingClientRect();
  return {
    above: list.scrollTop > 1,
    below: list.scrollHeight - list.clientHeight - list.scrollTop > 1,
    hidden: watched.filter((file) => {
      const row = rowOf(list, file);
      const middle = row && (row.top + row.bottom) / 2;
      return middle !== undefined && (middle < top || middle > bottom);
    }),
  };
}

// How far the list has to scroll for the row of `file` to be in sight.
function offBy(list: HTMLElement, file: string): number {
  const row = rowOf(list, file);
  if (!row) return 0;
  const { top, bottom } = list.getBoundingClientRect();
  const over = row.top - top - OVER;
  return over < 0 ? over : Math.min(over, Math.max(0, row.bottom + UNDER - bottom));
}
