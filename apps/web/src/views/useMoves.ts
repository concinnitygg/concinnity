// The motion between two drawings of a list of things that come, go and move:
// what stays slides to its new place, and what is new comes in. Each thing is
// marked `data-k` with its key. One marked `data-spawn` comes from what made
// it, the thing keyed "coordinator" or else "msg", and an agent's card draws the
// branch it is on as it comes. Where a person asks for less motion, nothing
// travels and what is new only fades in.

import { useLayoutEffect, useRef, type RefObject } from "react";
import { land, type Flight } from "../state/flight";

const EASE = "cubic-bezier(0.2, 0.8, 0.2, 1)";
// How long a prompt takes from its bar to the head of its run, and what comes
// after it waits.
const FLIGHT_MS = 520;
const AFTER_FLIGHT_MS = 400;
// Between one new thing and the next, for this many of them. The rest come in
// with the last, so a long list is not slow to show.
const STAGGER_MS = 70;
const STAGGERED = 8;

// Where a thing is laid out in its box, whatever moves it now.
interface Place {
  x: number;
  y: number;
  width: number;
  height: number;
}

// `signature` changes when things come, go or change places, and nothing moves
// for any other drawing, nor for the first, unless `prompt` just left its bar.
export function useMoves(box: RefObject<HTMLElement | null>, signature: string, prompt?: string) {
  const last = useRef<{ signature: string; width: number; places: Map<string, Place> } | null>(null);
  useLayoutEffect(() => {
    const el = box.current;
    if (!el) return;
    const had = last.current;
    const flight = had || prompt === undefined ? null : land(prompt);
    // A prompt lands at the top of the page.
    if (flight) el.closest(".view")?.scrollTo(0, 0);
    const things = [...el.querySelectorAll<HTMLElement>("[data-k]")];
    const places = new Map(things.map((thing) => [thing.dataset.k ?? "", placeIn(thing, el)]));
    const width = el.clientWidth;
    last.current = { signature, width, places };
    // Places from before the window changed are nowhere to come from.
    const moved = had !== null && had.signature !== signature && had.width === width;
    if (moved || flight) animate(things, had?.places ?? new Map<string, Place>(), places, flight);
  });
}

function placeIn(thing: HTMLElement, box: HTMLElement): Place {
  let x = 0;
  let y = 0;
  for (let at: HTMLElement | null = thing; at && at !== box; at = at.offsetParent as HTMLElement | null) {
    x += at.offsetLeft;
    y += at.offsetTop;
  }
  return { x, y, width: thing.offsetWidth, height: thing.offsetHeight };
}

function animate(
  things: HTMLElement[],
  had: Map<string, Place>,
  places: Map<string, Place>,
  flight: Flight | null,
) {
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const msg = places.get("msg");
  let spawned = 0;
  for (const thing of things) {
    const key = thing.dataset.k ?? "";
    const to = places.get(key);
    const was = had.get(key);
    if (!to) continue;
    if (calm) {
      if (!was) thing.animate([{ opacity: 0 }, { opacity: 1 }], 160);
    } else if (was) {
      // The prompt is always first, and is held in view as the page scrolls,
      // so where it was says nothing of a move.
      if (key !== "msg") slide(thing, was, to);
    } else if (key === "msg") {
      if (flight) fly(thing, flight);
    } else if ("spawn" in thing.dataset && msg) {
      const delay = (flight ? AFTER_FLIGHT_MS : 0) + Math.min(spawned++, STAGGERED) * STAGGER_MS;
      const from = had.get("coordinator") ?? { ...msg, y: msg.y + msg.height - 24 - to.height / 2, height: to.height };
      grow(thing, from, to, delay);
      branch(thing, delay);
    } else {
      thing.animate([{ opacity: 0, transform: "translateY(10px)" }, { opacity: 1, transform: "none" }], {
        duration: 320,
        delay: flight ? AFTER_FLIGHT_MS : 0,
        fill: "backwards",
        easing: EASE,
      });
    }
  }
}

function middles(from: Place, to: Place): string {
  const dx = from.x + from.width / 2 - to.x - to.width / 2;
  const dy = from.y + from.height / 2 - to.y - to.height / 2;
  return `translate(${dx}px, ${dy}px)`;
}

// From one place to another, forming anew where its size is another too.
function slide(thing: HTMLElement, from: Place, to: Place) {
  if (Math.abs(from.width - to.width) > 40) {
    grow(thing, from, to, 0);
  } else if (Math.abs(from.x - to.x) + Math.abs(from.y - to.y) >= 2) {
    thing.animate([{ transform: middles(from, to) }, { transform: "none" }], { duration: 420, easing: EASE });
  }
}

function grow(thing: HTMLElement, from: Place, to: Place, delay: number) {
  thing.animate(
    [
      { transform: `${middles(from, to)} scale(0.86)`, opacity: 0 },
      { opacity: 1, offset: 0.45 },
      { transform: "none", opacity: 1 },
    ],
    { duration: 420, delay, fill: "backwards", easing: EASE },
  );
}

// The words leave the bar and land at the top, where their box forms round
// them.
function fly(thing: HTMLElement, flight: Flight) {
  const words = (thing.querySelector("[data-words]") ?? thing).getBoundingClientRect();
  const transform = `translate(${flight.left - words.left}px, ${flight.top - words.top}px)`;
  thing.animate([{ transform, borderColor: "transparent", boxShadow: "none" }, { transform: "none" }], {
    duration: FLIGHT_MS,
    easing: EASE,
  });
}

// The branch to a new agent's card, the `::after` of the place it is in, is drawn
// from the trunk out to it, bright at first.
function branch(thing: HTMLElement, delay: number) {
  const place = thing.parentElement;
  if (!place?.matches(".agents > li")) return;
  place.animate(
    [
      { clipPath: "circle(0 at var(--trunk-side) 0)", borderColor: "var(--accent)" },
      { clipPath: "circle(60px at var(--trunk-side) 0)", borderColor: "var(--accent)", offset: 0.35 },
      { clipPath: "circle(60px at var(--trunk-side) 0)" },
    ],
    { duration: 1100, delay, fill: "backwards", easing: "ease-out", pseudoElement: "::after" },
  );
}
