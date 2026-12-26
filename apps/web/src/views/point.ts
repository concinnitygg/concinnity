// Leads the person to a thing on the page: brings it into sight, rings it for a
// moment and gives it the focus, so the keyboard goes on from there. It takes a
// `tabIndex` of -1 for that.

export const RING_MS = 1800;

// Scrolls no further than it has to. One too tall for the room that its scroll
// margins leave is shown from its top.
function bringIntoSight(thing: HTMLElement) {
  const { scrollMarginTop, scrollMarginBottom } = getComputedStyle(thing);
  const needs = thing.offsetHeight + parseFloat(scrollMarginTop) + parseFloat(scrollMarginBottom);
  const room = thing.closest(".view")?.clientHeight ?? window.innerHeight;
  thing.scrollIntoView({ block: needs > room ? "start" : "nearest" });
}

export function pointAt(thing: HTMLElement | null) {
  if (!thing) return;
  bringIntoSight(thing);
  thing.focus({ preventScroll: true });
  // How a prompt ended is a line in the prompt's box, which is ringed whole.
  const box = thing.closest(".run-message") ?? thing;
  const ring = { outline: "3px solid var(--warn)", outlineOffset: "3px" };
  box.animate([ring, { ...ring, offset: 0.6 }, { ...ring, outlineColor: "transparent" }], RING_MS);
}
