// Keeps the keyboard's place where Play gives way to Stop and back: the button
// pressed leaves the page, so the one that takes its place takes the focus,
// once it can, unless the person has moved on meanwhile.

import { useEffect, useRef, type MouseEvent, type RefObject } from "react";

const START = ".session-start";
const STOP = ".session-stop";

// The button that takes the pressed one's place, while it is awaited.
interface Awaited {
  pressed: Element;
  next: string;
}

// `box` holds the buttons. Returns what its clicks are told to.
export function useKeptFocus(box: RefObject<HTMLElement | null>): (e: MouseEvent) => void {
  const awaited = useRef<Awaited | null>(null);
  useEffect(() => {
    const wait = awaited.current;
    if (!wait) return;
    // Focus anywhere but on the pressed button, or on nothing once that one
    // is gone, is the person's own move.
    const active = document.activeElement;
    if (active && active !== document.body && active !== wait.pressed) {
      awaited.current = null;
      return;
    }
    const button = box.current?.querySelector<HTMLButtonElement>(wait.next);
    if (!button || button.disabled) return;
    button.focus();
    awaited.current = null;
  });
  return (e) => {
    const target = e.target as HTMLElement;
    const start = target.closest(START);
    const stop = target.closest(STOP);
    if (start) awaited.current = { pressed: start, next: STOP };
    else if (stop) awaited.current = { pressed: stop, next: START };
  };
}
